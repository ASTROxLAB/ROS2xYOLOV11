// The status banner (one word for what the tractor does, the reason, what to do now), the connection dot in the
// top bar and the browser tab title.

import { reasonKeys, t } from "./i18n.js";
import type { TractorState } from "./types.js";
import { $ } from "./util.js";

type Kind = "ok" | "off" | "warn" | "bad";

const BANNER_ICON: Record<Kind, string> = {
  ok: "#i-nozzle",
  off: "#i-pause",
  warn: "#i-alert",
  bad: "#i-hand",
};

function setBanner(
  kind: Kind,
  title: string,
  reason: string,
  action: string,
  icon?: string,
): void {
  $("banner").className = `banner ${kind}`;
  $<SVGUseElement>("banner-use").setAttribute(
    "href",
    icon ?? BANNER_ICON[kind],
  );
  $("state").textContent = title;
  $("reason").textContent = reason;
  const act = $("action");
  act.textContent = action;
  act.hidden = !action;
}

/** Banner, connection dot and tab title from the newest state. */
export function renderBanner(s: TractorState): void {
  $("tractor").textContent = s.tractor;
  document.title = `${t("tab_run")} · ${s.tractor}`;
  const link = $("link");
  link.textContent = s.connected
    ? t(s.screens === 1 ? "link_ok" : "link_ok_n", { n: s.screens })
    : t("link_noctl");
  link.className = `chip ${s.connected ? "ok" : "bad"}`;

  const estop = s.checks.find((c) => c.name === "Emergency stop");
  const open = s.nozzles.filter((n) => n.open).map((n) => n.id);
  if (!s.connected) setBanner("bad", t("st_noctl"), t("r_noctl"), t("a_noctl"));
  else if (estop && !estop.ok && s.status !== "Spraying")
    setBanner("bad", t("st_estop"), t("r_estop"), t("a_estop"));
  else if (s.status === "Spraying")
    setBanner(
      "ok",
      t("st_spraying"),
      open.length
        ? t("sp_open", { list: open.join(", ") })
        : t(s.mode === "crop" ? "sp_look_crop" : "sp_look_weed"),
      "",
    );
  else if (s.status === "Off")
    setBanner("off", t("st_off"), t("r_off"), t("a_off"));
  else if (s.status.startsWith("Blocked")) {
    const parts = s.status
      .replace(/^Blocked:\s*/, "")
      .split("; ")
      .map(reasonKeys);
    setBanner(
      "warn",
      t("st_waiting"),
      parts.map((p) => p[0]).join(" "),
      parts[0]?.[1] ?? "",
    );
  } else setBanner("off", t("st_starting"), t("r_starting"), "");
}

/** Nothing heard from the tractor for a while. */
export function renderBannerLost(): void {
  setBanner("bad", t("st_lost"), t("r_lost"), t("a_lost"), "#i-nolink");
  const link = $("link");
  link.textContent = t("link_lost");
  link.className = "chip bad";
}
