#ifndef OV_MSCKF_GTSAM_GRAPH_INSPECTOR_H
#define OV_MSCKF_GTSAM_GRAPH_INSPECTOR_H

#include <Eigen/Core>
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/nonlinear/IncrementalFixedLagSmoother.h>

#include "backend/factors/GpsEnuFactor.h"

namespace ov_gtsam_backend {

struct GraphNodeViz {
  uint64_t id = 0;
  char symbol = 'x';
  gtsam::Pose3 pose_G;
  bool has_gps = false;
  bool has_prior = false;
};

struct GraphEdgeViz {
  enum class Type : uint8_t {
    ODOMETRY = 0,
    LOOP_CLOSURE = 1,
    GPS_ANCHOR = 2,
    PRIOR = 3
  };

  Type type = Type::ODOMETRY;
  Eigen::Vector3d p1_G = Eigen::Vector3d::Zero();
  Eigen::Vector3d p2_G = Eigen::Vector3d::Zero();
};

struct GraphSnapshot {
  uint64_t sequence = 0;  // Increments on every new capture so visualizer can skip unchanged frames
  double timestamp = 0.0;
  std::vector<GraphNodeViz> nodes;
  std::vector<GraphEdgeViz> edges;
};

class GraphInspector {
 public:
  explicit GraphInspector(uint32_t capture_every_n = 5, bool enabled = true)
      : capture_every_n_(capture_every_n > 0 ? capture_every_n : 1),
        enabled_(enabled) {}

  void setEnabled(bool enabled) { enabled_.store(enabled, std::memory_order_relaxed); }
  bool isEnabled() const { return enabled_.load(std::memory_order_relaxed); }
  void setCaptureEveryN(uint32_t n) { capture_every_n_ = (n > 0) ? n : 1; }

  /**
   * @brief Call inside GTSAMBackendFixedLag::processKeyframe() right after smoother_.calculateEstimate().
   *        Runs in O(V + E) only once every N updates, and uses try_lock() so it never blocks the backend.
   */
  void maybeCapture(double timestamp,
                    const gtsam::IncrementalFixedLagSmoother& smoother,
                    const gtsam::Values& estimate) {
    if (!enabled_.load(std::memory_order_relaxed)) {
      return;
    }
    if ((++update_counter_ % capture_every_n_) != 0) {
      return;
    }

    // Build snapshot into local stack vectors first (outside snapshot_mtx_)
    GraphSnapshot snap;
    snap.sequence = ++sequence_counter_;
    snap.timestamp = timestamp;
    snap.nodes.reserve(estimate.size());

    // Fast lookup table for active Pose3 indices (we skip velocity and bias nodes)
    std::unordered_map<gtsam::Key, size_t> key_to_idx;
    key_to_idx.reserve(estimate.size());

    for (const auto& key_val : estimate) {
      const auto* pose_val = dynamic_cast<const gtsam::GenericValue<gtsam::Pose3>*>(&key_val.value);
      if (!pose_val) continue;

      const gtsam::Key key = key_val.key;
      const gtsam::Symbol sym(key);
      key_to_idx.emplace(key, snap.nodes.size());
      snap.nodes.push_back(GraphNodeViz{
          sym.index(),
          static_cast<char>(sym.chr()),
          pose_val->value(),
          false,
          false});
    }

    const gtsam::NonlinearFactorGraph& factors = smoother.getFactors();
    snap.edges.reserve(factors.size());

    for (const auto& factor : factors) {
      if (!factor) continue;

      if (const auto between = std::dynamic_pointer_cast<gtsam::BetweenFactor<gtsam::Pose3>>(factor)) {
        const gtsam::Key k1 = between->key1();
        const gtsam::Key k2 = between->key2();
        const auto it1 = key_to_idx.find(k1);
        const auto it2 = key_to_idx.find(k2);
        if (it1 == key_to_idx.end() || it2 == key_to_idx.end()) continue;

        const uint64_t idx1 = gtsam::Symbol(k1).index();
        const uint64_t idx2 = gtsam::Symbol(k2).index();
        const auto type = (idx2 == idx1 + 1) ? GraphEdgeViz::Type::ODOMETRY
                                             : GraphEdgeViz::Type::LOOP_CLOSURE;

        snap.edges.push_back(GraphEdgeViz{
            type,
            snap.nodes[it1->second].pose_G.translation(),
            snap.nodes[it2->second].pose_G.translation()});
      } else if (const auto gps = std::dynamic_pointer_cast<gtsam::GPSFactor>(factor)) {
        const auto it = key_to_idx.find(gps->key());
        if (it == key_to_idx.end()) continue;

        snap.nodes[it->second].has_gps = true;
        snap.edges.push_back(GraphEdgeViz{
            GraphEdgeViz::Type::GPS_ANCHOR,
            snap.nodes[it->second].pose_G.translation(),
            gps->measurementIn()});
      } else if (const auto gps_arm = std::dynamic_pointer_cast<gtsam::GPSFactorArm>(factor)) {
        const auto it = key_to_idx.find(gps_arm->key());
        if (it == key_to_idx.end()) continue;

        snap.nodes[it->second].has_gps = true;
        snap.edges.push_back(GraphEdgeViz{
            GraphEdgeViz::Type::GPS_ANCHOR,
            snap.nodes[it->second].pose_G.translation(),
            gps_arm->measurementIn()});
      } else if (const auto gps_enu = std::dynamic_pointer_cast<GpsEnuFactor>(factor)) {
        const auto it = key_to_idx.find(gps_enu->key1());
        if (it == key_to_idx.end()) continue;

        snap.nodes[it->second].has_gps = true;

        gtsam::Point3 meas_G = gps_enu->measurementIn();
        if (estimate.exists(gps_enu->key2()) && estimate.exists(gps_enu->key3())) {
          const double psi = estimate.at<double>(gps_enu->key2());
          const gtsam::Point3 p_EinG = estimate.at<gtsam::Point3>(gps_enu->key3());
          // R_z(psi) rotates E -> G
          const double c = std::cos(psi), s = std::sin(psi);
          Eigen::Matrix3d R_EtoG;
          R_EtoG <<  c, -s, 0.0,
                    s,  c, 0.0,
                    0.0, 0.0, 1.0;
          meas_G = R_EtoG * gps_enu->measurementIn() + p_EinG;
        }

        snap.edges.push_back(GraphEdgeViz{
            GraphEdgeViz::Type::GPS_ANCHOR,
            snap.nodes[it->second].pose_G.translation(),
            meas_G});
      } else if (const auto prior = std::dynamic_pointer_cast<gtsam::PriorFactor<gtsam::Pose3>>(factor)) {
        if (const auto it = key_to_idx.find(prior->key()); it != key_to_idx.end()) {
          snap.nodes[it->second].has_prior = true;
        }
      }
    }

    // Non-blocking swap: if the RViz thread is currently reading, drop this snapshot rather than stall
    std::unique_lock<std::mutex> lock(snapshot_mtx_, std::try_to_lock);
    if (lock.owns_lock()) {
      cached_snapshot_ = std::move(snap);
    }
  }

  /**
   * @brief Called by the visualization thread. Returns false if no new snapshot has been captured
   *        since `last_seen_seq`, avoiding redundant MarkerArray allocations.
   */
  bool copyIfNewer(uint64_t& last_seen_seq, GraphSnapshot& out) const {
    std::lock_guard<std::mutex> lock(snapshot_mtx_);
    if (cached_snapshot_.sequence == 0 || cached_snapshot_.sequence == last_seen_seq) {
      return false;
    }
    last_seen_seq = cached_snapshot_.sequence;
    out = cached_snapshot_;
    return true;
  }

 private:
  uint32_t capture_every_n_ = 5;
  std::atomic<bool> enabled_{true};
  uint64_t update_counter_ = 0;
  uint64_t sequence_counter_ = 0;

  mutable std::mutex snapshot_mtx_;
  GraphSnapshot cached_snapshot_;
};

} // namespace ov_gtsam_backend

#endif  // OV_MSCKF_GTSAM_GRAPH_INSPECTOR_H