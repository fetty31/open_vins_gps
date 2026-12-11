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

namespace ov_gtsam_backend {

struct GraphNodeViz {
  uint64_t id = 0;
  char symbol = 'x';
  double timestamp = 0.0;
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

class GTSAMGraphInspector {
 public:
  explicit GTSAMGraphInspector(uint32_t capture_every_n = 5, bool enabled = true)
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
                    const gtsam::Values& estimate,
                    const std::deque<std::pair<gtsam::Key, double>>& active_keyframes) {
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
    snap.nodes.reserve(active_keyframes.size());

    // Fast lookup table for active keyframe indices
    std::unordered_map<gtsam::Key, size_t> key_to_idx;
    key_to_idx.reserve(active_keyframes.size());

    for (const auto& [key, ts] : active_keyframes) {
      if (!estimate.exists(key)) continue;
      const gtsam::Symbol sym(key);
      key_to_idx.emplace(key, snap.nodes.size());
      snap.nodes.push_back(GraphNodeViz{
          sym.index(),
          static_cast<char>(sym.chr()),
          ts,
          estimate.at<gtsam::Pose3>(key),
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
        if (!estimate.exists(k1) || !estimate.exists(k2)) continue;

        const uint64_t idx1 = gtsam::Symbol(k1).index();
        const uint64_t idx2 = gtsam::Symbol(k2).index();
        const auto type = (idx2 == idx1 + 1) ? GraphEdgeViz::Type::ODOMETRY
                                             : GraphEdgeViz::Type::LOOP_CLOSURE;

        snap.edges.push_back(GraphEdgeViz{
            type,
            estimate.at<gtsam::Pose3>(k1).translation(),
            estimate.at<gtsam::Pose3>(k2).translation()});
      } else if (const auto gps = std::dynamic_pointer_cast<gtsam::GPSFactor>(factor)) {
        const gtsam::Key k = gps->key();
        if (!estimate.exists(k)) continue;

        if (auto it = key_to_idx.find(k); it != key_to_idx.end()) {
          snap.nodes[it->second].has_gps = true;
        }
        snap.edges.push_back(GraphEdgeViz{
            GraphEdgeViz::Type::GPS_ANCHOR,
            estimate.at<gtsam::Pose3>(k).translation(),
            gps->measurementIn()});
      } else if (const auto gps_arm = std::dynamic_pointer_cast<gtsam::GPSFactorArm>(factor)) {
        const gtsam::Key k = gps_arm->key();
        if (!estimate.exists(k)) continue;

        if (auto it = key_to_idx.find(k); it != key_to_idx.end()) {
          snap.nodes[it->second].has_gps = true;
        }
        snap.edges.push_back(GraphEdgeViz{
            GraphEdgeViz::Type::GPS_ANCHOR,
            estimate.at<gtsam::Pose3>(k).translation(),
            gps_arm->measurementIn()});
      } else if (const auto prior = std::dynamic_pointer_cast<gtsam::PriorFactor<gtsam::Pose3>>(factor)) {
        if (auto it = key_to_idx.find(prior->key()); it != key_to_idx.end()) {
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