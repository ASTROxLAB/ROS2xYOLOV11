# /sprayer/targets: vision -> sprayer_control, once per processed frame, EMPTY when there is nothing to spray.
# The steady stream is also the vision heartbeat: when it stops for perception_timeout_s, the valves close.
std_msgs/Header header    # stamp = capture time of the newest frame in this step
SprayTarget[] targets
