# /sprayer/hw/status: hardware bridge -> sprayer_control, at least 10 times per second.
# When it stops for hardware_timeout_s, or reports a fault or the emergency stop, all valves close.
uint8 BOOM_UNKNOWN=0
uint8 BOOM_RAISED=1
uint8 BOOM_LOWERED=2
uint8 BOOM_MOVING=3
uint8 BOOM_FAULT=4

std_msgs/Header header
bool board_alive        # the bridge hears the valve board (its CAN heartbeat)
bool estop_pressed      # emergency stop pressed
uint32 open_mask        # valves the board reports open (same bits as ValveCommand.open_mask)
uint8 boom_state        # BOOM_* above
uint16 fault_code       # 0 = no fault; other values are defined by the board firmware
string fault_text       # short text for the operator screen; empty when fault_code = 0
