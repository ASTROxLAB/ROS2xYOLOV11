// What the tractor sends and accepts. Must match snapshot() and command() in web_gateway.py.

export type Side = "left" | "right" | "center";
export type Mode = "weed" | "crop";
export type BoomState = "unknown" | "raised" | "lowered" | "moving" | "fault";

export interface Nozzle {
  id: number;
  zone_id: number;
  camera: number;
  channel: number; // valve board channel, 0 = not wired (1..24)
  x: number; // where its strip starts in the camera picture (px)
  w: number; // strip width (px)
  enabled: boolean; // channel active or not (SolenoidChannel.enabled)
  open: boolean; // as the valve board reports it
  sprays: number; // openings in this job
}

export interface NozzleDraft {
  id: number;
  zone_id: number;
  camera: number;
  channel: number;
  x: number;
  w: number;
  enabled: boolean;
}

export interface RecordLast {
  target_mode: Mode;
  spraying_enabled: boolean;
  boom_state: BoomState;
  solenoid_bitmask: number;
  speed_mps: number;
  detection_count: number;
}

export interface RecordSummary {
  active: boolean;
  count: number;
  total_detections: number;
  last: RecordLast | null;
}

export interface Check {
  name: string; // "Spray control", "Vision", ... (translated with CHECK_KEYS)
  ok: boolean;
  detail: string;
}

export interface Camera {
  id: number;
  side: Side;
  live: boolean; // a picture from this camera arrived in the last 3 s
}

export interface Line {
  camera: number;
  y_ratio: number; // orange line height, 0 = top of the picture
  distance_m: number; // orange line to the nozzles on the ground
}

export interface Settings {
  source: "factory" | "saved" | "unsaved";
  saved_at: string | null;
  warning: string;
  can_save: boolean;
}

export interface Job {
  targets: number;
  sprays: number;
  late: number;
  missed: number;
  spraying_s: number;
  open_pct: number | null;
  saving_pct: number | null;
}

export interface TractorState {
  tractor: string;
  connected: boolean; // spray control is running
  screens: number;
  status: string; // "Spraying", "Off", "Blocked: <reason>; <reason>", or "" while starting
  switched_on: boolean;
  spraying: boolean;
  mode: Mode;
  boom: BoomState;
  recording: string; // session folder, "idle" or "error: ..."
  record: RecordSummary; // live summary from /sprayer/record/data (SprayRecord)
  nozzles: Nozzle[];
  image_width_px: number;
  max_channels: number;
  config_rev: number;
  lines: Line[];
  spray_length_m: number;
  settings: Settings;
  job: Job;
  checks: Check[];
  diag: Record<string, string>;
  diag_message: string;
  camera: boolean; // a camera picture arrived in the last 3 s
  cameras: Camera[];
  needs_code: boolean;
  support: string;
  // "ready", "off" (not allowed on this computer) or "no_permission" (run add_service.sh)
  poweroff: "ready" | "off" | "no_permission";
}

export type Command =
  | { cmd: "enable"; on: boolean }
  | { cmd: "mode"; mode: Mode }
  | { cmd: "boom"; dir: "raise" | "lower" | "stop"; press?: number }
  | { cmd: "record"; on: boolean }
  | { cmd: "test_nozzle"; nozzle: number }
  | { cmd: "set_solenoid_map"; channels: { nozzle_id: number; channel: number; enabled: boolean }[] }
  | {
      cmd: "set_nozzle_zones";
      zones: { nozzle_id: number; zone_id: number; camera_id: number; zone_start_x: number; zone_width: number }[];
    }
  | { cmd: "set_nozzle_config"; nozzles: NozzleDraft[] }
  | {
      cmd: "save_setup";
      rows: { zone_id: number; x: number; w: number }[];
      nozzles: { id: number; channel: number; enabled: boolean }[];
      lines: Line[];
    }
  | { cmd: "reset_config" }
  | { cmd: "reset_job" }
  | { cmd: "poweroff" };

// answer of POST /api/cmd, the page translates key
export interface CommandReply {
  ok: boolean;
  key: string;
  msg: string;
}
