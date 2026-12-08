"""Per-update radio energy for a wearable that reports buffered vital-sign samples over BLE or LoRa.

Constants come from public datasheets or are marked ASSUMPTION (and listed in the manuscript):
  * nRF52840 product specification v1.7: TX 4.8 mA at 0 dBm, RX 4.6 mA, LE 1M PHY.
  * SX1261/2 datasheet and Semtech AN1200.13: LoRa time on air; TX 25 mA at +14 dBm (DC-DC), RX 4.6 mA.
  * LoRaWAN Regional Parameters RP002 (EU868): DR3 (SF9/125 kHz) maximum application payload 115 bytes.
  * ETSI EN 300 220-2: 1 % duty cycle on the g1 sub-band (36 s of airtime per hour).
"""
import math
import numpy as np

V_BAT = 3.0
# ---------------------------------------------------------------- BLE (connect-on-demand)
I_TX_BLE, I_RX_BLE = 4.8e-3, 4.6e-3
T_ADV_PDU = (1 + 4 + 2 + 37 + 3) * 8 * 1e-6        # 37-byte legacy advertising PDU on LE 1M (s)
T_ADV_LISTEN = 0.2e-3                              # ASSUMPTION: listen window after each ADV_IND (s)
N_ADV_EVENTS = 5                                   # ASSUMPTION: mean advertising events before the hub connects
N_SETUP_EVENTS = 6                                 # ASSUMPTION: empty connection events for setup and teardown
T_IFS, T_WIDEN, T_RAMP = 150e-6, 50e-6, 140e-6
I_MCU, T_MCU_WAKE = 3.0e-3, 5.0e-3                 # ASSUMPTION: MCU active current and wake time per update
BLE_MAX_PDU = 244                                  # LE Data Length Extension payload (bytes)
BLE_PDU_OVH = 1 + 4 + 2 + 4 + 3                    # preamble, access address, header, L2CAP, CRC (bytes)


def _ble_event(pdu_bytes):
    t_tx = (BLE_PDU_OVH + pdu_bytes) * 8e-6
    t_rx = (BLE_PDU_OVH) * 8e-6 + T_IFS + T_WIDEN
    return V_BAT * (I_TX_BLE * (t_tx + T_RAMP) + I_RX_BLE * (t_rx + T_RAMP))


E_ADV = V_BAT * 3 * (I_TX_BLE * (T_ADV_PDU + T_RAMP) + I_RX_BLE * T_ADV_LISTEN)
E0_BLE = N_ADV_EVENTS * E_ADV + N_SETUP_EVENTS * _ble_event(0) + V_BAT * I_MCU * T_MCU_WAKE


def ble_update_energy(n_bytes):
    """Energy (J) of one connect-send-disconnect update carrying n_bytes of application payload."""
    n_pdu = max(1, math.ceil(n_bytes / BLE_MAX_PDU))
    full, rem = divmod(n_bytes, BLE_MAX_PDU)
    e = full * _ble_event(BLE_MAX_PDU) + (_ble_event(rem) if rem or n_pdu == 1 else 0.0)
    return E0_BLE + e


# ---------------------------------------------------------------- LoRa (class A, unconfirmed uplinks)
SF, BW, CR, N_PRE = 9, 125e3, 1, 8
LORA_MAX_APP = 115                                  # EU868 DR3
LORA_OVH = 13                                       # MHDR + FHDR + FPort + MIC
I_TX_LORA, I_RX_LORA, V_LORA = 25e-3, 4.6e-3, 3.3
E_WAKE_LORA = 0.15e-3                               # ASSUMPTION: MCU wake and SPI per frame (J)
DC_FRACTION, DC_BUCKET = 0.01, 36.0                 # ETSI g1 sub-band


def lora_toa(pl_bytes, sf=SF):
    de = 1.0 if sf >= 11 else 0.0
    tsym = (2.0 ** sf) / BW
    num = 8 * pl_bytes - 4 * sf + 28 + 16
    nsym = 8 + max(math.ceil(num / (4 * (sf - 2 * de))) * (CR + 4), 0)
    return (N_PRE + 4.25) * tsym + nsym * tsym


def lora_frame_energy(app_bytes, sf=SF):
    toa = lora_toa(app_bytes + LORA_OVH, sf)
    tsym = (2.0 ** sf) / BW
    t_rx = 8 * tsym + 8 * (2.0 ** 12) / BW          # RX1 and RX2 preamble search with no downlink
    return V_LORA * (I_TX_LORA * toa + I_RX_LORA * t_rx) + E_WAKE_LORA, toa


def lora_update(n_bytes):
    """(energy J, total airtime s) of one update split into frames of at most LORA_MAX_APP bytes."""
    e = t = 0.0
    left = max(n_bytes, 1)
    while left > 0:
        b = min(left, LORA_MAX_APP)
        ef, tf = lora_frame_energy(b)
        e += ef; t += tf; left -= b
    return e, t


def tables(max_bytes=4000):
    """Lookup tables indexed by payload bytes, used by the compiled simulator."""
    eb = np.array([ble_update_energy(b) for b in range(max_bytes + 1)])
    el = np.zeros(max_bytes + 1); tl = np.zeros(max_bytes + 1)
    for b in range(max_bytes + 1):
        el[b], tl[b] = lora_update(b)
    return eb, el, tl


# ---------------------------------------------------------------- payload model
HDR_BYTES = 4          # device id, sequence number, flags
OBS_BYTES = 2          # parameter/minute code + 8-bit quantised value


if __name__ == '__main__':
    print('E_ADV %.1f uJ, E0_BLE %.1f uJ' % (E_ADV * 1e6, E0_BLE * 1e6))
    for b in (6, 30, 120, 244, 600):
        e, t = lora_update(b)
        print(b, 'BLE %.1f uJ' % (ble_update_energy(b) * 1e6), 'LoRa %.2f mJ, %.3f s' % (e * 1e3, t))
