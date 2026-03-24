#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <Eigen/Dense>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>
#include <sys/stat.h>
#include <unistd.h>

#include "Eva.h"

// Definitions for globals declared as extern in Eva.h.
bool add_overlap = false;
bool low_inlieratio = false;
bool no_logs = false;

class MacSlamNode {
public:
    MacSlamNode() : nh_(), pnh_("~"), frame_count_(0), has_prev_(false) {
        pnh_.param<std::string>("input_topic", input_topic_, "/rayz_points");
        pnh_.param<std::string>("map_topic", map_topic_, "/mac_slam/map");
        pnh_.param<std::string>("work_dir", work_dir_, "/tmp/mac_slam");
        pnh_.param("skip_frames", skip_frames_, 0);
        pnh_.param("map_voxel_leaf", map_voxel_leaf_, 0.2f);
        pnh_.param("feature_voxel_mul", feature_voxel_mul_, 8.0f);
        pnh_.param("descriptor_radius_mul", descriptor_radius_mul_, 5.0f);
        pnh_.param("cmp_thresh", cmp_thresh_, 0.99f);
        pnh_.param("ratio_thresh", ratio_thresh_, 0.93f);
        pnh_.param("topk_limit", topk_limit_, 2500);

        if (access(work_dir_.c_str(), 0)) {
            mkdir(work_dir_.c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
        }

        map_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(map_topic_, 1, true);
        sub_ = nh_.subscribe(input_topic_, 1, &MacSlamNode::cloudCallback, this);

        map_cloud_.reset(new pcl::PointCloud<pcl::PointXYZ>);
        prev_cloud_raw_.reset(new pcl::PointCloud<pcl::PointXYZ>);
        world_T_prev_.setIdentity();

        ROS_INFO("MAC SLAM node started. topic=%s, skip=%d, map_voxel=%.3f, ratio=%.3f, topk=%d",
                 input_topic_.c_str(), skip_frames_, map_voxel_leaf_, ratio_thresh_, topk_limit_);
    }

private:
    bool readEstimation(const std::string& est_path, Eigen::Matrix4d& est) {
        std::ifstream in(est_path);
        if (!in.is_open()) {
            return false;
        }
        Eigen::Matrix4d mat;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                if (!(in >> mat(r, c))) {
                    return false;
                }
            }
        }
        est = mat;
        return true;
    }

    void publishMap(const std_msgs::Header& header) {
        sensor_msgs::PointCloud2 out_msg;
        pcl::toROSMsg(*map_cloud_, out_msg);
        out_msg.header = header;
        out_msg.header.frame_id = "map";
        map_pub_.publish(out_msg);
    }

    void downsampleMapInPlace() {
        if (map_cloud_->empty() || map_voxel_leaf_ <= 0) {
            return;
        }
        pcl::VoxelGrid<pcl::PointXYZ> vg;
        vg.setInputCloud(map_cloud_);
        vg.setLeafSize(map_voxel_leaf_, map_voxel_leaf_, map_voxel_leaf_);
        pcl::PointCloud<pcl::PointXYZ>::Ptr ds(new pcl::PointCloud<pcl::PointXYZ>);
        vg.filter(*ds);
        map_cloud_.swap(ds);
    }

    void cloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
        using Clock = std::chrono::steady_clock;
        auto frame_start = Clock::now();
        auto stage_tic = frame_start;
        auto stage_toc = frame_start;
        auto elapsed_s = [&](const Clock::time_point& t0, const Clock::time_point& t1) -> double {
            return std::chrono::duration<double>(t1 - t0).count();
        };
        double t_convert = 0.0;
        double t_resolution = 0.0;
        double t_downsample = 0.0;
        double t_descriptor = 0.0;
        double t_matching = 0.0;
        double t_registration = 0.0;
        double t_read_est = 0.0;
        double t_map_update = 0.0;
        double t_publish = 0.0;

        ++frame_count_;
        const int stride = std::max(1, skip_frames_ + 1);
        if ((frame_count_ - 1) % stride != 0) {
            return;
        }

        pcl::PointCloud<pcl::PointXYZ>::Ptr curr_raw(new pcl::PointCloud<pcl::PointXYZ>);
        pcl::fromROSMsg(*msg, *curr_raw);
        stage_toc = Clock::now();
        t_convert = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;
        if (curr_raw->empty()) {
            return;
        }

        if (!has_prev_) {
            *prev_cloud_raw_ = *curr_raw;
            *map_cloud_ = *curr_raw;
            auto map_start = Clock::now();
            downsampleMapInPlace();
            auto map_end = Clock::now();
            t_map_update = elapsed_s(map_start, map_end);
            auto pub_start = Clock::now();
            publishMap(msg->header);
            auto pub_end = Clock::now();
            t_publish = elapsed_s(pub_start, pub_end);
            has_prev_ = true;
            ROS_INFO("Initialized map with first processed frame, points=%zu", map_cloud_->size());
            const double t_total = elapsed_s(frame_start, Clock::now());
            ROS_INFO("Frame timing(s): convert=%.4f map_update=%.4f publish=%.4f total=%.4f",
                     t_convert, t_map_update, t_publish, t_total);
            return;
        }

        float src_resolution = MeshResolution_mr_compute(prev_cloud_raw_);
        float des_resolution = MeshResolution_mr_compute(curr_raw);
        float resolution = (src_resolution + des_resolution) * 0.5f;
        float downsample = std::max(feature_voxel_mul_ * resolution, 1e-3f);
        stage_toc = Clock::now();
        t_resolution = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;

        pcl::PointCloud<pcl::PointXYZ>::Ptr prev_ds(new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr curr_ds(new pcl::PointCloud<pcl::PointXYZ>);
        Voxel_grid_downsample(prev_cloud_raw_, prev_ds, downsample);
        Voxel_grid_downsample(curr_raw, curr_ds, downsample);
        stage_toc = Clock::now();
        t_downsample = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;

        std::vector<std::vector<float>> prev_feat;
        std::vector<std::vector<float>> curr_feat;
        FPFH_descriptor(prev_ds, downsample * descriptor_radius_mul_, prev_feat);
        FPFH_descriptor(curr_ds, downsample * descriptor_radius_mul_, curr_feat);
        stage_toc = Clock::now();
        t_descriptor = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;

        std::vector<Corre_3DMatch> correspondence;
        correspondence.reserve(prev_ds->size());
        feature_matching(prev_ds, curr_ds, prev_feat, curr_feat, correspondence,
                         ratio_thresh_, topk_limit_, false, false, 8);
        ROS_INFO("Registration input: prev_ds=%zu curr_ds=%zu correspondence=%zu",
                 prev_ds->size(), curr_ds->size(), correspondence.size());
        stage_toc = Clock::now();
        t_matching = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;
        if (correspondence.size() < 3) {
            ROS_WARN("Too few correspondences (%zu), skip frame.", correspondence.size());
            *prev_cloud_raw_ = *curr_raw;
            const double t_total = elapsed_s(frame_start, Clock::now());
            ROS_INFO("Frame timing(s): convert=%.4f resolution=%.4f downsample=%.4f descriptor=%.4f matching=%.4f total=%.4f",
                     t_convert, t_resolution, t_downsample, t_descriptor, t_matching, t_total);
            return;
        }

        std::vector<double> ov_label(correspondence.size(), 0.0);
        bool ok = registration(prev_cloud_raw_, curr_raw, correspondence, ov_label, work_dir_, resolution, cmp_thresh_, false);
        stage_toc = Clock::now();
        t_registration = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;
        if (!ok) {
            ROS_WARN("Registration failed, skip map update.");
            *prev_cloud_raw_ = *curr_raw;
            const double t_total = elapsed_s(frame_start, Clock::now());
            ROS_INFO("Frame timing(s): convert=%.4f resolution=%.4f downsample=%.4f descriptor=%.4f matching=%.4f registration=%.4f total=%.4f",
                     t_convert, t_resolution, t_downsample, t_descriptor, t_matching, t_registration, t_total);
            return;
        }

        Eigen::Matrix4d prev_T_curr;
        if (!readEstimation(work_dir_ + "/est.txt", prev_T_curr)) {
            stage_toc = Clock::now();
            t_read_est = elapsed_s(stage_tic, stage_toc);
            ROS_WARN("Cannot read est.txt, skip map update.");
            *prev_cloud_raw_ = *curr_raw;
            const double t_total = elapsed_s(frame_start, Clock::now());
            ROS_INFO("Frame timing(s): convert=%.4f resolution=%.4f downsample=%.4f descriptor=%.4f matching=%.4f registration=%.4f read_est=%.4f total=%.4f",
                     t_convert, t_resolution, t_downsample, t_descriptor, t_matching, t_registration, t_read_est, t_total);
            return;
        }
        stage_toc = Clock::now();
        t_read_est = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;

        // registration estimates prev->curr, convert to world pose of current frame.
        Eigen::Matrix4d world_T_curr = world_T_prev_ * prev_T_curr.inverse();
        pcl::PointCloud<pcl::PointXYZ>::Ptr curr_in_world(new pcl::PointCloud<pcl::PointXYZ>);
        pcl::transformPointCloud(*curr_raw, *curr_in_world, world_T_curr);

        *map_cloud_ += *curr_in_world;
        downsampleMapInPlace();
        stage_toc = Clock::now();
        t_map_update = elapsed_s(stage_tic, stage_toc);
        stage_tic = stage_toc;
        publishMap(msg->header);
        stage_toc = Clock::now();
        t_publish = elapsed_s(stage_tic, stage_toc);

        world_T_prev_ = world_T_curr;
        *prev_cloud_raw_ = *curr_raw;

        const size_t correspondence_count = correspondence.size();
        correspondence.clear();
        correspondence.shrink_to_fit();
        prev_feat.clear();
        prev_feat.shrink_to_fit();
        curr_feat.clear();
        curr_feat.shrink_to_fit();

        const double t_total = elapsed_s(frame_start, Clock::now());
        ROS_INFO("Frame timing(s): convert=%.4f resolution=%.4f downsample=%.4f descriptor=%.4f matching=%.4f registration=%.4f read_est=%.4f map_update=%.4f publish=%.4f total=%.4f correspondences=%zu",
                 t_convert, t_resolution, t_downsample, t_descriptor, t_matching, t_registration, t_read_est, t_map_update, t_publish, t_total, correspondence_count);
    }

private:
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;
    ros::Subscriber sub_;
    ros::Publisher map_pub_;

    std::string input_topic_;
    std::string map_topic_;
    std::string work_dir_;
    int skip_frames_;
    float map_voxel_leaf_;
    float feature_voxel_mul_;
    float descriptor_radius_mul_;
    float cmp_thresh_;
    float ratio_thresh_;
    int topk_limit_;

    int frame_count_;
    bool has_prev_;
    PointCloudPtr prev_cloud_raw_;
    PointCloudPtr map_cloud_;
    Eigen::Matrix4d world_T_prev_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "mac_slam_node");
    MacSlamNode node;
    ros::spin();
    return 0;
}

