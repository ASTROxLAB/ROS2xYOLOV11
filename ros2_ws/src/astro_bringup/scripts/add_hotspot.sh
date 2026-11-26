#!/usr/bin/env bash
# Configure (or remove) an auto-boot 2.4 GHz Wi-Fi Hotspot on the Mini-PC / Jetson via NetworkManager.
# Fixed gateway IP: 10.42.0.1 -> farmer opens http://10.42.0.1:8080 on phone or tablet.
#
# Safe to preview on your laptop without touching Wi-Fi:
#   ros2 run astro_bringup add_hotspot.sh --password sprayer123 --dry-run
# Run on the tractor Mini-PC / Jetson (once):
#   ros2 run astro_bringup add_hotspot.sh --ssid ASTRO-SPRAYER --password sprayer123
# Restore normal home/office Wi-Fi anytime:
#   ros2 run astro_bringup add_hotspot.sh --remove
set -euo pipefail

CON_NAME="astro-hotspot"
SSID="ASTRO-SPRAYER"
PASS=""
IFACE=""
IP_CIDR="10.42.0.1/24"
REMOVE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --ssid)     SSID="$2"; shift 2;;
        --password) PASS="$2"; shift 2;;
        --ifname)   IFACE="$2"; shift 2;;
        --ip)       IP_CIDR="$2"; shift 2;;
        --remove)   REMOVE=1; shift;;
        --dry-run)  DRY_RUN=1; shift;;
        -h|--help)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0;;
        *) echo "[error] unknown option: $1"; exit 1;;
    esac
done

run() {
    if (( DRY_RUN )); then
        echo "[dry-run] $*"
    else
        "$@"
    fi
}

if (( REMOVE )); then
    run sudo nmcli connection delete "$CON_NAME" || true
    echo "Removed hotspot '$CON_NAME'. Normal Wi-Fi connections are active again."
    exit 0
fi

if [[ ${#PASS} -lt 8 || ${#PASS} -gt 63 ]]; then
    echo "[error] --password is required and must be 8..63 characters (WPA2)."
    exit 1
fi

if [[ -z "$IFACE" ]]; then
    IFACE="$(nmcli -t -f DEVICE,TYPE device 2>/dev/null | awk -F: '$2=="wifi"{print $1; exit}' || true)"
    [[ -z "$IFACE" && $DRY_RUN -eq 1 ]] && IFACE="wlan0"
fi
[[ -n "$IFACE" ]] || { echo "[error] No Wi-Fi adapter found (pass --ifname wlan0)."; exit 1; }

if (( ! DRY_RUN )); then
    sudo nmcli connection delete "$CON_NAME" 2>/dev/null || true
else
    echo "[dry-run] sudo nmcli connection delete $CON_NAME (if existing)"
fi

run sudo nmcli connection add type wifi ifname "$IFACE" con-name "$CON_NAME" autoconnect yes ssid "$SSID" \
    connection.autoconnect-priority 100 \
    802-11-wireless.mode ap \
    802-11-wireless.band bg \
    802-11-wireless.powersave 2 \
    ipv4.method shared \
    ipv4.addresses "$IP_CIDR" \
    ipv6.method ignore \
    wifi-sec.key-mgmt wpa-psk \
    wifi-sec.proto rsn \
    wifi-sec.pairwise ccmp \
    wifi-sec.group ccmp \
    wifi-sec.psk "$PASS"

run sudo nmcli connection up "$CON_NAME"

if command -v ufw >/dev/null 2>&1 && sudo -n ufw status 2>/dev/null | grep -q "Status: active"; then
    run sudo ufw allow 8080/tcp
fi

HOST_IP="${IP_CIDR%/*}"
echo "Hotspot ready (starts automatically at every power-on):"
echo "  Wi-Fi SSID : $SSID   (interface: $IFACE)"
echo "  Tablet URL : http://$HOST_IP:8080"
echo "  Restore normal Wi-Fi anytime: ros2 run astro_bringup add_hotspot.sh --remove"
