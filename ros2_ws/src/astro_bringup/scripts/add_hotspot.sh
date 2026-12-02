#!/usr/bin/env bash
# Configure (or remove) an auto-boot 2.4 GHz Wi-Fi Hotspot + Captive Portal on the Mini-PC / Jetson.
# Connecting a phone or tablet automatically pops open the Sprayer Web UI (iOS / Android / Windows).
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
PORT=8080
PORTAL=1
REMOVE=0
DRY_RUN=0

DNSMASQ_CONF="/etc/NetworkManager/dnsmasq-shared.d/astro-portal.conf"
DISPATCHER_SCRIPT="/etc/NetworkManager/dispatcher.d/90-astro-hotspot"

while [[ $# -gt 0 ]]; do
    case $1 in
        --ssid)       SSID="$2"; shift 2;;
        --password)   PASS="$2"; shift 2;;
        --ifname)     IFACE="$2"; shift 2;;
        --ip)         IP_CIDR="$2"; shift 2;;
        --port)       PORT="$2"; shift 2;;
        --no-portal)  PORTAL=0; shift;;
        --remove)     REMOVE=1; shift;;
        --dry-run)    DRY_RUN=1; shift;;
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
    if [[ -x "$DISPATCHER_SCRIPT" ]]; then
        WIFI_DEV="$(nmcli -t -f DEVICE,TYPE device 2>/dev/null | awk -F: '$2=="wifi"{print $1; exit}' || true)"
        if [[ -n "$WIFI_DEV" ]]; then
            run sudo env CONNECTION_ID="$CON_NAME" "$DISPATCHER_SCRIPT" "$WIFI_DEV" down || true
        fi
    fi
    run sudo rm -f "$DNSMASQ_CONF" "$DISPATCHER_SCRIPT"
    run sudo nmcli connection delete "$CON_NAME" || true
    echo "Removed hotspot '$CON_NAME' and captive portal rules. Normal Wi-Fi connections are active again."
    exit 0
fi

if [[ ${#PASS} -lt 8 || ${#PASS} -gt 63 ]]; then
    echo "[error] --password is required and must be 8..63 characters (WPA2)."
    exit 1
fi
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
    echo "[error] --port must be 1..65535."
    exit 1
fi

if [[ -z "$IFACE" ]]; then
    IFACE="$(nmcli -t -f DEVICE,TYPE device 2>/dev/null | awk -F: '$2=="wifi"{print $1; exit}' || true)"
    [[ -z "$IFACE" && $DRY_RUN -eq 1 ]] && IFACE="wlan0"
fi
[[ -n "$IFACE" ]] || { echo "[error] No Wi-Fi adapter found (pass --ifname wlan0)."; exit 1; }

HOST_IP="${IP_CIDR%/*}"

if (( ! DRY_RUN )); then
    if [[ -x "$DISPATCHER_SCRIPT" ]]; then
        sudo env CONNECTION_ID="$CON_NAME" "$DISPATCHER_SCRIPT" "$IFACE" down 2>/dev/null || true
    fi
    sudo nmcli connection delete "$CON_NAME" 2>/dev/null || true
else
    echo "[dry-run] sudo nmcli connection delete $CON_NAME (if existing)"
fi

if (( PORTAL )); then
    if (( DRY_RUN )); then
        echo "[dry-run] write $DNSMASQ_CONF (every DNS name -> $HOST_IP)"
        echo "[dry-run] write $DISPATCHER_SCRIPT (redirect $IFACE tcp:80 -> :$PORT, isolate hotspot forwarding)"
    else
        sudo mkdir -p /etc/NetworkManager/dnsmasq-shared.d /etc/NetworkManager/dispatcher.d
        sudo tee "$DNSMASQ_CONF" >/dev/null <<EOF
# Managed by add_hotspot.sh — captive portal auto-open for $CON_NAME
# Every name points here: the phone's "is there internet?" check reaches web_console, which sends it to the app.
# No DHCP option 114: phones expect a JSON API over HTTPS there; a web page can make them say "no internet".
no-resolv
address=/#/$HOST_IP
EOF
        sudo tee "$DISPATCHER_SCRIPT" >/dev/null <<EOF
#!/usr/bin/env bash
# Managed by add_hotspot.sh — redirect port 80 captive portal probes on $CON_NAME to web_console (:$PORT)
IFACE_ARG="\${1:-}"
ACTION="\${2:-}"
[[ "\${CONNECTION_ID:-}" == "$CON_NAME" && -n "\$IFACE_ARG" ]] || exit 0
case "\$ACTION" in
    up)
        iptables -t nat -C PREROUTING -i "\$IFACE_ARG" -p tcp --dport 80 -j REDIRECT --to-ports $PORT 2>/dev/null \\
            || iptables -t nat -I PREROUTING 1 -i "\$IFACE_ARG" -p tcp --dport 80 -j REDIRECT --to-ports $PORT
        iptables -C FORWARD -i "\$IFACE_ARG" ! -d $IP_CIDR -j REJECT 2>/dev/null \\
            || iptables -I FORWARD 1 -i "\$IFACE_ARG" ! -d $IP_CIDR -j REJECT
        ;;
    down)
        iptables -t nat -D PREROUTING -i "\$IFACE_ARG" -p tcp --dport 80 -j REDIRECT --to-ports $PORT 2>/dev/null || true
        iptables -D FORWARD -i "\$IFACE_ARG" ! -d $IP_CIDR -j REJECT 2>/dev/null || true
        ;;
esac
EOF
        sudo chown root:root "$DISPATCHER_SCRIPT"
        sudo chmod 0755 "$DISPATCHER_SCRIPT"
    fi
else
    run sudo rm -f "$DNSMASQ_CONF" "$DISPATCHER_SCRIPT"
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

if (( PORTAL )); then
    run sudo env CONNECTION_ID="$CON_NAME" "$DISPATCHER_SCRIPT" "$IFACE" up
fi

if command -v ufw >/dev/null 2>&1 && sudo -n ufw status 2>/dev/null | grep -q "Status: active"; then
    run sudo ufw allow "$PORT/tcp"
    if (( PORTAL )); then
        run sudo ufw allow 80/tcp
    fi
fi

echo "Hotspot ready (starts automatically at every power-on):"
echo "  Wi-Fi SSID : $SSID   (interface: $IFACE)"
echo "  Tablet URL : http://$HOST_IP:$PORT  (also http://$HOST_IP)"
if (( PORTAL )); then
    echo "  Auto-open  : enabled (phones/tablets pop open the Web UI automatically on Wi-Fi connect)"
fi
echo "  Restore normal Wi-Fi anytime: ros2 run astro_bringup add_hotspot.sh --remove"
