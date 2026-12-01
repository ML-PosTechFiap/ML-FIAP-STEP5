"""Generates the support manual used by the RAG: an ORIGINAL, fictional Wi-Fi router manual (English).

Usage: uv run python scripts/generate_manual.py  →  manuals/orbitlink-ax3000-user-manual.pdf

The product ("Orbitlink AX3000", by the fictional "Orbitlink Networks") and every fact in it were written for this
project, so there is no copyright issue and the evaluation questions have known answers (src/rag/evaluation.py).
Each chapter starts on a new page; the page numbers printed in the footer match the PDF pages.
"""

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "manuals" / "orbitlink-ax3000-user-manual.pdf"

PRODUCT = "Orbitlink AX3000"

# (title, [paragraphs or ("table", rows)]) — one chapter per page.
CHAPTERS: list[tuple[str, list]] = [
    (
        f"{PRODUCT} Dual-Band Wi-Fi 6 Router — User Manual",
        [
            "Document version 2.1. This manual covers hardware revision B and firmware 3.x of the Orbitlink AX3000. "
            "Orbitlink Networks is a fictional company; this document was written for an academic project.",
            "Contents: 1 Safety and package contents (page 2). 2 Hardware overview (page 3). 3 Installation "
            "(page 4). 4 First-time setup (page 5). 5 Wi-Fi settings (page 6). 6 Security (page 7). 7 Guest network "
            "and parental controls (page 8). 8 Firmware update (page 9). 9 Reset and recovery (page 10). 10 LED "
            "indicators (page 11). 11 Troubleshooting (page 12). 12 Error codes (page 13). 13 Technical "
            "specifications (page 14). 14 Warranty and support (page 15).",
            "Read the safety instructions before installing the router. Keep this manual for future reference.",
        ],
    ),
    (
        "1. Safety and Package Contents",
        [
            "Use only the 12 V / 2 A power adapter supplied in the box. Using a different adapter can damage the "
            "router and voids the warranty.",
            "Operate the router between 0 °C and 40 °C, with relative humidity between 10% and 90% (non-condensing). "
            "Do not cover the ventilation slots on the top and bottom of the case.",
            "Keep the router at least 20 cm away from people during operation, as required for radio equipment.",
            "Package contents: one Orbitlink AX3000 router, one 12 V / 2 A power adapter, one 1.5 m Cat6 Ethernet "
            "cable, one vertical stand and one quick start guide. If anything is missing, contact the store where "
            "you bought the product.",
        ],
    ),
    (
        "2. Hardware Overview",
        [
            "Front panel: five LED indicators — Power, Internet, 2.4 GHz, 5 GHz and WPS (see chapter 10).",
            "Back panel, from left to right: the DC power jack, the ON/OFF power button, one blue 2.5 Gbps WAN port "
            "for the modem, four yellow 1 Gbps LAN ports (LAN1 to LAN4), one USB 3.0 port and the recessed RESET "
            "button.",
            "Side panel: the WPS button. Bottom label: serial number, MAC address, default Wi-Fi network names "
            "(SSIDs) and the default Wi-Fi password.",
            "The USB 3.0 port can share a storage drive on the local network (formats exFAT, NTFS and FAT32, up to "
            "4 TB). Printers are not supported on the USB port.",
        ],
    ),
    (
        "3. Installation",
        [
            "Step 1: Turn off your modem. Step 2: Connect the supplied Ethernet cable from the modem to the blue WAN "
            "port of the router. Step 3: Connect the power adapter to the router and press the ON/OFF button. "
            "Step 4: Turn the modem back on and wait about 2 minutes until the Internet LED turns solid white.",
            "Placement: put the router in a central, elevated and open location, away from microwave ovens, "
            "cordless phones and thick concrete walls. Do not place it inside a cabinet.",
            "Wall mounting: use two screws 10 cm apart (screw head diameter 6 to 8 mm). Mount the router with the "
            "ports facing down.",
        ],
    ),
    (
        "4. First-Time Setup",
        [
            "Connect a computer or phone to the router using the default Wi-Fi network name and password printed on "
            "the bottom label, or with an Ethernet cable on any yellow LAN port.",
            "Open a web browser and go to http://orbit.setup or http://192.168.50.1. The default administrator "
            "password is printed on the bottom label; you must create a new administrator password on first login. "
            "The administrator password must have at least 10 characters.",
            "The setup wizard detects the internet connection type automatically (DHCP, PPPoE or static IP). For "
            "PPPoE, enter the user name and password given by your internet provider.",
            "You can also use the Orbitlink Home app (Android and iOS) to complete the setup by scanning the QR code "
            "on the bottom label.",
        ],
    ),
    (
        "5. Wi-Fi Settings",
        [
            "The router broadcasts two bands: 2.4 GHz (up to 574 Mbps, better range) and 5 GHz (up to 2402 Mbps, "
            "higher speed). Smart Connect is enabled by default: both bands use one network name and the router "
            "steers each device to the best band.",
            "To change the network name (SSID) or the Wi-Fi password, open Settings > Wireless. The Wi-Fi password "
            "must have between 8 and 63 characters.",
            "Channel selection is automatic by default. To reduce interference, you can set the 2.4 GHz channel to "
            "1, 6 or 11 and use a channel width of 20 MHz in crowded areas.",
            "Mesh: up to three Orbitlink AX3000 units can be linked as a mesh system. Press the WPS button on the "
            "main router and then on the new unit within 2 minutes.",
        ],
    ),
    (
        "6. Security",
        [
            "The default Wi-Fi security mode is WPA2/WPA3-Personal mixed. For best protection, choose WPA3-Personal "
            "in Settings > Wireless > Security if all your devices support it.",
            "The built-in firewall is enabled by default. Remote management from the internet is disabled by "
            "default; enable it only if needed, in Settings > Administration > Remote Access, using port 8443.",
            "WPS can be disabled in Settings > Wireless > WPS. Disable WPS if you do not use it.",
            "After five wrong administrator passwords, the login page is locked for 10 minutes.",
        ],
    ),
    (
        "7. Guest Network and Parental Controls",
        [
            "The guest network gives visitors internet access without access to your local devices. Enable it in "
            "Settings > Guest Network. You can create up to two guest networks per band, and set an access duration "
            "of 1 hour, 4 hours, 1 day or unlimited.",
            "Parental controls: create a profile per family member in Settings > Parental Controls, add the "
            "member's devices, and set daily time limits and bedtime schedules. Website filtering uses categories "
            "such as adult content, gambling and social media.",
            "Paused devices lose internet access immediately and recover it when the pause ends.",
        ],
    ),
    (
        "8. Firmware Update",
        [
            "Automatic updates are enabled by default: the router checks for new firmware every day at 3:00 AM "
            "and installs it when no device is active.",
            "Manual update: open Settings > Administration > Firmware and click Check for Update. To update "
            "offline, download the .bin file from the support site and choose Upload Firmware.",
            "During a firmware update the Power LED blinks amber. The update takes about 5 minutes. Do NOT turn off "
            "the router or disconnect the power during the update; an interrupted update may require the recovery "
            "procedure in chapter 9.",
            "The current firmware version is shown on the Dashboard. Firmware 3.2 added WPA3 support for guest "
            "networks.",
        ],
    ),
    (
        "9. Reset and Recovery",
        [
            "Restart (reboot): press the ON/OFF button, wait 10 seconds and press it again. Settings are kept.",
            "Factory reset: with the router powered on, press and hold the recessed RESET button with a paper clip "
            "for 10 seconds, until all LEDs blink white. The router restarts in about 3 minutes with the factory "
            "settings: the default Wi-Fi name, Wi-Fi password and administrator password from the bottom label. "
            "All custom settings are erased.",
            "Recovery mode (after a failed firmware update): turn the router off, hold the RESET button, turn the "
            "router on and keep holding for 15 seconds until the Power LED blinks red. Connect a computer to LAN1, "
            "set its IP address to 192.168.50.10 and open http://192.168.50.1 to upload the firmware file.",
        ],
    ),
    (
        "10. LED Indicators",
        [
            (
                "table",
                [
                    ["LED", "State", "Meaning"],
                    ["Power", "Solid white", "Router is on and working normally"],
                    ["Power", "Blinking amber", "Firmware update in progress — do not power off"],
                    ["Power", "Blinking red", "Recovery mode"],
                    ["Internet", "Solid white", "Connected to the internet"],
                    ["Internet", "Solid amber", "WAN cable connected but no internet access"],
                    ["Internet", "Off", "No cable in the WAN port"],
                    ["2.4 GHz / 5 GHz", "Solid white", "Band enabled"],
                    ["2.4 GHz / 5 GHz", "Off", "Band disabled"],
                    ["WPS", "Blinking white", "WPS pairing in progress (2 minutes)"],
                    ["WPS", "Solid red", "WPS pairing failed"],
                ],
            ),
            "All LEDs can be turned off at night with LED Night Mode in Settings > System.",
        ],
    ),
    (
        "11. Troubleshooting",
        [
            "No internet (Internet LED solid amber): restart the modem and then the router; check that the cable is "
            "in the blue WAN port; for PPPoE, confirm the user name and password with your provider.",
            "Slow Wi-Fi: move closer to the router or remove obstacles; connect to the 5 GHz band; change the "
            "2.4 GHz channel to 1, 6 or 11; update the firmware.",
            "Wi-Fi network not visible: check that the 2.4 GHz and 5 GHz LEDs are on; check that Hide SSID is "
            "disabled in Settings > Wireless.",
            "Forgot the administrator password: there is no password recovery; perform a factory reset (chapter 9) "
            "and configure the router again.",
            "Device keeps disconnecting: disable Smart Connect and connect the device to one band; check that the "
            "device does not have a MAC filter or a parental control pause.",
            "Overheating: make sure the ventilation slots are not covered and the room is below 40 °C.",
        ],
    ),
    (
        "12. Error Codes",
        [
            "Error codes are shown on the Dashboard and in the Orbitlink Home app.",
            (
                "table",
                [
                    ["Code", "Meaning", "What to do"],
                    ["E101", "WAN cable not detected", "Connect the modem to the blue WAN port"],
                    ["E102", "PPPoE authentication failed", "Check the PPPoE user name and password"],
                    ["E103", "No IP address from the modem (DHCP timeout)", "Restart the modem, then the router"],
                    ["E201", "Firmware file invalid or corrupted", "Download the .bin file again"],
                    ["E202", "Firmware update interrupted", "Use recovery mode (chapter 9)"],
                    ["E301", "Overheating protection activated", "Improve ventilation; router reduces power"],
                    ["E401", "USB drive not supported", "Use exFAT, NTFS or FAT32, up to 4 TB"],
                    ["E501", "Mesh unit unreachable", "Move the unit closer and pair again with WPS"],
                ],
            ),
        ],
    ),
    (
        "13. Technical Specifications",
        [
            (
                "table",
                [
                    ["Item", "Specification"],
                    ["Wi-Fi standard", "Wi-Fi 6 (802.11ax), dual band"],
                    ["Speed", "2.4 GHz up to 574 Mbps; 5 GHz up to 2402 Mbps"],
                    ["Antennas", "4 internal antennas, 2x2 MU-MIMO, beamforming"],
                    ["Ports", "1x 2.5 Gbps WAN, 4x 1 Gbps LAN, 1x USB 3.0"],
                    ["Processor / memory", "Quad-core 1.5 GHz, 512 MB RAM, 256 MB flash"],
                    ["Security", "WPA3-Personal, WPA2-Personal, firewall, guest network isolation"],
                    ["Power", "12 V / 2 A adapter, maximum consumption 18 W"],
                    ["Dimensions / weight", "230 x 150 x 45 mm, 480 g"],
                    ["Operating temperature", "0 °C to 40 °C"],
                    ["Maximum devices", "Up to 128 connected devices"],
                ],
            ),
        ],
    ),
    (
        "14. Warranty and Support",
        [
            "The Orbitlink AX3000 has a 2-year limited warranty from the date of purchase, covering manufacturing "
            "defects. The warranty does not cover damage from lightning, liquids, physical impact or the use of a "
            "non-original power adapter.",
            "Before contacting support, write down the serial number from the bottom label and the error code shown "
            "on the Dashboard, if any.",
            "Support is available through the Orbitlink Home app chat and the support site, Monday to Friday, "
            "8 AM to 8 PM.",
        ],
    ),
]


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, f"{PRODUCT} User Manual — fictional document for academic use")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {document.page}")
    canvas.restoreState()


def build(output: Path = OUTPUT) -> Path:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=9)
    story = []
    for index, (title, blocks) in enumerate(CHAPTERS):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Title"] if index == 0 else styles["Heading1"]))
        story.append(Spacer(1, 0.3 * cm))
        for block in blocks:
            if isinstance(block, tuple) and block[0] == "table":
                table = Table(block[1], repeatRows=1, hAlign="LEFT")
                table.setStyle(
                    TableStyle(
                        [
                            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
                            ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ]
                    )
                )
                story += [table, Spacer(1, 0.4 * cm)]
            else:
                story.append(Paragraph(block, body))
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        title=f"{PRODUCT} User Manual",
        author="Orbitlink Networks (fictional)",
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return output


if __name__ == "__main__":
    path = build(Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT)
    print(f"Manual gerado em {path}")
