# /sprayer/hw/boom_cmd: sprayer_control -> hardware bridge (Reliable).
# The motor runs until STOP, a limit switch, or the board's own timeout.
uint8 STOP=0
uint8 RAISE=1
uint8 LOWER=2

std_msgs/Header header
uint8 command           # STOP, RAISE or LOWER
