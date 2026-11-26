// The values that change while the page runs and that several modules read. Everything else is local to its module.

import type { TractorState } from "./types.js";

export const app: {
  /** Newest message from /api/events; null until the first one arrives. */
  state: TractorState | null;
  /** Date.now() when that message arrived. */
  lastUpdate: number;
  /** Start is being held down (its label shows "Keep holding…" and must not be redrawn). */
  holding: boolean;
} = {
  state: null,
  lastUpdate: 0,
  holding: false,
};
