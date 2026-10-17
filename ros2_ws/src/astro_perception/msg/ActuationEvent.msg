# Published once per target plant when its root crosses the trigger band (after spatial lockout).
# An end-effector node turns this into a timed command: delay = distance(camera view -> tool) / speed - tool latency.
std_msgs/Header header                  # stamp = capture time of the triggering frame, frame_id = camera frame
int32 camera_id
int32 track_id
string class_name
float32 score
float32 root_x_px
float32 root_y_px
bool ground_valid
float32 ground_x_mm
float32 ground_y_mm
float32 vx_px                           # image velocity (px / frame) at trigger time
float32 vy_px
