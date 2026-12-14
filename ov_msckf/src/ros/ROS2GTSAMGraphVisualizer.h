#ifndef GTSAM_GRAPH_VISUALIZER_H
#define GTSAM_GRAPH_VISUALIZER_H

#include <rclcpp/rclcpp.hpp>
#include <string>
#include <visualization_msgs/msg/marker_array.hpp>

#include "backend/GTSAMGraphInspector.h"

/**
 * @brief Renders a GTSAM factor graph snapshot as a layered RViz MarkerArray.
 *
 * RViz Color & Namespace Legend (toggleable under MarkerArray -> Namespaces):
 *  - graph/nodes       [SPHERE_LIST]: Keyframe Pose3 vertices in the sliding window
 *      * Magenta (0.95, 0.20, 0.95): Anchored by a PriorFactor<Pose3>
 *      * Green   (0.15, 0.95, 0.25): Anchored by a GPSFactor / GPSFactorArm
 *      * Cyan    (0.20, 0.75, 1.00): Unanchored VIO keyframe pose
 *  - graph/node_axes   [LINE_LIST]  : Local body-frame orientation triads (every `axis_stride` nodes)
 *      * Red   (1.0, 0.0, 0.0): +X body axis
 *      * Green (0.0, 1.0, 0.0): +Y body axis
 *      * Blue  (0.0, 0.0, 1.0): +Z body axis
 *  - graph/odom_edges  [LINE_LIST]  : Light grey (0.85, 0.85, 0.85) sequential BetweenFactor<Pose3> edges
 *  - graph/loop_edges  [LINE_LIST]  : Gold/Yellow (1.00, 0.85, 0.10) non-sequential loop-closure edges
 *  - graph/gps_tethers [LINE_LIST]  : Orange (1.00, 0.50, 0.00) lines linking pose nodes to GPS measurements
 *  - graph/gps_targets [CUBE_LIST]  : Dark orange (1.00, 0.45, 0.00) cubes at the GPS measurement positions in G
 */
class GTSAMGraphVisualizer {
 public:
  struct Options {
    std::string topic = "gtsam_factor_graph";
    std::string frame_id = "global";
    double node_scale = 0.16;        // Diameter (m) of keyframe spheres
    double edge_width = 0.03;        // Line thickness (m) of graph edges
    double gps_target_scale = 0.12;  // Side length (m) of GPS measurement cubes
    double axis_length = 0.25;       // Length (m) of RGB body-frame axes
    size_t axis_stride = 5;          // Draw RGB orientation triad every N nodes (0 = off)
  };

  GTSAMGraphVisualizer(rclcpp::Node::SharedPtr node, const Options& opts)
      : node_(std::move(node)), opts_(opts) {
    pub_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(opts_.topic, 10);
  }

  explicit GTSAMGraphVisualizer(rclcpp::Node::SharedPtr node)
      : node_(std::move(node)), opts_(Options()) {
    pub_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(opts_.topic, 10);
  }

  /**
   * @brief Automatically toggles backend capture based on active RViz subscribers,
   *        and publishes a MarkerArray only when a new snapshot is ready.
   */
  void publish(ov_gtsam_backend::GTSAMGraphInspector& inspector) {
    if (!pub_ || !node_) return;

    // Zero backend overhead when RViz is not subscribed to this topic
    const bool has_listeners = (pub_->get_subscription_count() > 0);
    inspector.setEnabled(has_listeners);
    if (!has_listeners) {
      return;
    }

    // Skip rebuilding MarkerArray if no new throttled snapshot was captured
    if (!inspector.copyIfNewer(last_published_seq_, snap_buf_)) {
      return;
    }

    const rclcpp::Time stamp = node_->now();
    visualization_msgs::msg::MarkerArray ma;
    ma.markers.reserve(6);

    // Helper to initialize a batched list marker in the graph frame
    auto make_marker = [&](const std::string& ns, int id, int type, double scale) {
      visualization_msgs::msg::Marker m;
      m.header.frame_id = opts_.frame_id;
      m.header.stamp = stamp;
      m.ns = ns;
      m.id = id;
      m.type = type;
      m.action = visualization_msgs::msg::Marker::ADD;
      m.pose.orientation.w = 1.0;
      m.color.r = 1.0f;
      m.color.g = 1.0f;
      m.color.b = 1.0f;
      m.color.a = 1.0f;  // Required so RViz2 does not cull per-vertex colored markers
      m.scale.x = scale;
      if (type != visualization_msgs::msg::Marker::LINE_LIST) {
        m.scale.y = scale;
        m.scale.z = scale;
      }
      return m;
    };

    auto to_pt = [](const Eigen::Vector3d& v) {
      geometry_msgs::msg::Point p;
      p.x = v.x();
      p.y = v.y();
      p.z = v.z();
      return p;
    };

    auto make_color = [](float r, float g, float b, float a = 1.0f) {
      std_msgs::msg::ColorRGBA c;
      c.r = r;
      c.g = g;
      c.b = b;
      c.a = a;
      return c;
    };

    // 1. Keyframe Pose3 vertices (single SPHERE_LIST with per-vertex colors)
    auto nodes_m = make_marker("graph/nodes", 0, visualization_msgs::msg::Marker::SPHERE_LIST, opts_.node_scale);
    // 2. Body-frame RGB orientation triads (X=Red, Y=Green, Z=Blue)
    auto axes_m = make_marker("graph/node_axes", 0, visualization_msgs::msg::Marker::LINE_LIST, opts_.edge_width * 0.8);

    nodes_m.points.reserve(snap_buf_.nodes.size());
    nodes_m.colors.reserve(snap_buf_.nodes.size());

    for (size_t i = 0; i < snap_buf_.nodes.size(); ++i) {
      const auto& n = snap_buf_.nodes[i];
      const Eigen::Vector3d p = n.pose_G.translation();
      nodes_m.points.push_back(to_pt(p));

      // Color-code each vertex by its strongest constraining factor type
      if (n.has_prior) {
        nodes_m.colors.push_back(make_color(0.95f, 0.20f, 0.95f, 1.00f));  // Magenta: Prior-anchored pose
      } else if (n.has_gps) {
        nodes_m.colors.push_back(make_color(0.15f, 0.95f, 0.25f, 1.00f));  // Green: GPS-anchored pose
      } else {
        nodes_m.colors.push_back(make_color(0.20f, 0.75f, 1.00f, 0.90f));  // Cyan: Standard VIO pose
      }

      // Draw local orientation axes every `axis_stride` nodes to verify attitude without clutter
      if (opts_.axis_stride > 0 && (i % opts_.axis_stride) == 0) {
        const Eigen::Matrix3d R = n.pose_G.rotation().matrix();
        const double L = opts_.axis_length;

        // +X axis: Red
        axes_m.points.push_back(to_pt(p));
        axes_m.points.push_back(to_pt(p + L * R.col(0)));
        axes_m.colors.push_back(make_color(1.0f, 0.0f, 0.0f));
        axes_m.colors.push_back(make_color(1.0f, 0.0f, 0.0f));

        // +Y axis: Green
        axes_m.points.push_back(to_pt(p));
        axes_m.points.push_back(to_pt(p + L * R.col(1)));
        axes_m.colors.push_back(make_color(0.0f, 1.0f, 0.0f));
        axes_m.colors.push_back(make_color(0.0f, 1.0f, 0.0f));

        // +Z axis: Blue
        axes_m.points.push_back(to_pt(p));
        axes_m.points.push_back(to_pt(p + L * R.col(2)));
        axes_m.colors.push_back(make_color(0.0f, 0.0f, 1.0f));
        axes_m.colors.push_back(make_color(0.0f, 0.0f, 1.0f));
      }
    }

    // 3. Sequential odometry factors (BetweenFactor<Pose3> between k and k+1)
    auto odom_m = make_marker("graph/odom_edges", 0, visualization_msgs::msg::Marker::LINE_LIST, opts_.edge_width);
    odom_m.color = make_color(0.85f, 0.85f, 0.85f, 0.75f);  // Light grey: VIO relative odometry backbone

    // 4. Non-sequential loop-closure factors (BetweenFactor<Pose3> between non-adjacent keys)
    auto loop_m = make_marker("graph/loop_edges", 0, visualization_msgs::msg::Marker::LINE_LIST, opts_.edge_width * 1.6);
    loop_m.color = make_color(1.00f, 0.85f, 0.10f, 0.95f);  // Gold/Yellow: Loop-closure constraints

    // 5. GPS residual tethers (connects smoothed node position to GPS measurement in G)
    auto gps_line = make_marker("graph/gps_tethers", 0, visualization_msgs::msg::Marker::LINE_LIST, opts_.edge_width);
    gps_line.color = make_color(1.00f, 0.50f, 0.00f, 0.85f);  // Bright orange: Lever-arm + residual tether

    // 6. GPS measurement targets (raw GPS fix transformed into global frame G)
    auto gps_pts = make_marker("graph/gps_targets", 0, visualization_msgs::msg::Marker::CUBE_LIST, opts_.gps_target_scale);
    gps_pts.color = make_color(1.00f, 0.45f, 0.00f, 0.90f);  // Deep orange: GPS fix endpoint in G

    for (const auto& e : snap_buf_.edges) {
      switch (e.type) {
        case ov_gtsam_backend::GraphEdgeViz::Type::ODOMETRY:
          odom_m.points.push_back(to_pt(e.p1_G));
          odom_m.points.push_back(to_pt(e.p2_G));
          break;
        case ov_gtsam_backend::GraphEdgeViz::Type::LOOP_CLOSURE:
          loop_m.points.push_back(to_pt(e.p1_G));
          loop_m.points.push_back(to_pt(e.p2_G));
          break;
        case ov_gtsam_backend::GraphEdgeViz::Type::GPS_ANCHOR:
          gps_line.points.push_back(to_pt(e.p1_G));  // Smoothed IMU pose position
          gps_line.points.push_back(to_pt(e.p2_G));  // GPS measurement in G
          gps_pts.points.push_back(to_pt(e.p2_G));
          break;
        default:
          break;
      }
    }

    // Empty marker lists must be sent with action=DELETE so RViz clears stale geometry when factors slide out
    auto push_or_delete = [&](visualization_msgs::msg::Marker& m) {
      if (m.points.empty()) {
        m.action = visualization_msgs::msg::Marker::DELETE;
      }
      ma.markers.push_back(std::move(m));
    };

    push_or_delete(nodes_m);
    push_or_delete(axes_m);
    push_or_delete(odom_m);
    push_or_delete(loop_m);
    push_or_delete(gps_line);
    push_or_delete(gps_pts);

    pub_->publish(ma);
  }

 private:
  rclcpp::Node::SharedPtr node_;
  Options opts_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_;
  uint64_t last_published_seq_ = 0;
  ov_gtsam_backend::GraphSnapshot snap_buf_;
};

#endif  // GTSAM_GRAPH_VISUALIZER_H