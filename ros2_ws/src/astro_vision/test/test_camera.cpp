// CameraWorker with a GStreamer test camera that sends 15 frames and then stops, like an unplugged cable.

#include <gtest/gtest.h>

#include <opencv2/videoio/registry.hpp>
#include <rclcpp/rclcpp.hpp>

#include <chrono>
#include <memory>
#include <string>
#include <thread>

#include "astro_vision/vision_node.hpp"

using namespace std::chrono_literals;

namespace
{
    // 15 frames at 30 FPS (0.5 s), then the stream ends; a new open sends 15 more
    const std::string kShortCamera =
        "videotestsrc is-live=true num-buffers=15 ! video/x-raw,width=160,height=120,framerate=30/1"
        " ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1";

    std::unique_ptr<astro::CameraWorker> startShortCamera()
    {
        auto cam = std::make_unique<astro::CameraWorker>("test_cam", kShortCamera, false, false,
                                                         std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME),
                                                         rclcpp::get_logger("test_camera"));
        EXPECT_TRUE(cam->start()) << "could not open the GStreamer test camera";
        return cam;
    }

    template <typename Condition>
    bool waitFor(Condition condition, std::chrono::milliseconds timeout)
    {
        const auto end = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < end)
        {
            if (condition())
                return true;
            std::this_thread::sleep_for(10ms);
        }
        return condition();
    }
} // namespace

class CameraWorkerTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if (!cv::videoio_registry::hasBackend(cv::CAP_GSTREAMER))
            GTEST_SKIP() << "OpenCV is built without GStreamer";
    }
};

TEST_F(CameraWorkerTest, FpsFallsToZeroWhenTheCameraStopsSending)
{
    auto cam = startShortCamera();
    ASSERT_TRUE(waitFor([&] { return cam->fps() > 0.0; }, 3s)) << "no frames from the test camera";
    EXPECT_TRUE(waitFor([&] { return cam->fps() == 0.0; }, 3s))
        << "the stream ended but fps() still reports " << cam->fps();
}

TEST_F(CameraWorkerTest, CameraThatStopsSendingIsOpenedAgain)
{
    auto cam = startShortCamera();
    astro::CameraFrame frame;
    uint64_t newest = 0;
    const auto end = std::chrono::steady_clock::now() + 8s;
    while (newest <= 15 && std::chrono::steady_clock::now() < end)
        if (cam->next(newest, 100ms, frame))
            newest = frame.seq;
    EXPECT_GT(newest, 15u) << "no frame after the 15-frame stream ended: the camera was not opened again";
}
