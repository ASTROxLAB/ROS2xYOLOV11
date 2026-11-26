# /sprayer/record/data: sprayer_control -> app, at record_rate_hz while recording.
uint8 TARGET_WEED=0
uint8 TARGET_CROP=1

std_msgs/Header header       # v0.2: time of this record
uint8 target_mode            # TARGET_WEED or TARGET_CROP
bool spraying_enabled        # true = valves may open now (switched on and nothing blocks it)
uint8 boom_state             # HardwareStatus.BOOM_* (same numbers as /sprayer/boom/state)
uint32 solenoid_bitmask      # channels firing: bit 0 = channel 1 ... bit 23 = channel 24
float32 speed_mps            # tractor speed used for spray timing
uint16 detection_count       # v0.2: targets received since the previous record
