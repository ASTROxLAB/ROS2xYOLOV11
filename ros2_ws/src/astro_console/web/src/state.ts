// The values that change while the page runs and that several modules read. Everything else is local to its module.

import type { TractorState } from "./types.js";

export const app: {
  // newest state, null until the first one arrives
  state: TractorState | null;
  // Date.now() of that state
  lastUpdate: number;
  // Start is held down, do not redraw its label
  holding: boolean;
} = {
  state: null,
  lastUpdate: 0,
  holding: false,
};
