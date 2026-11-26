# All plants of one processing step (one frame per active camera, one batched GPU pass).
std_msgs/Header header                  # stamp = capture time of the newest frame in this step
uint64 frame_seq
PlantDetection[] detections
float32 capture_age_ms                  # oldest frame of the step: capture -> publish (worst-case in-node latency)
float32 preprocess_ms                   # host part of preprocessing (GPU work is in inference_ms)
float32 inference_ms                    # GPU preprocessing + TensorRT + output download, all views
float32 postprocess_ms                  # decoding + NMS + tracking + task, all views
float32 total_pipeline_ms
int32 active_tracks
int32 unique_sprayed
int32 duplicates_blocked
