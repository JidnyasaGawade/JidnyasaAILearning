"""Generates the PDF and DOCX seed documents in seed/documents/.

The .txt seed documents are checked in as plain files. The PDF and DOCX ones
are generated from the text below so their content is reviewable in a diff
and reproducible — and so the PDFs have real page breaks, which is what makes
page-level citations meaningful.

Run once (the outputs are already committed):
    python scripts/generate_seed_docs.py
"""

from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

OUT_DIR = Path(__file__).resolve().parent.parent / "seed" / "documents"

# --------------------------------------------------------------------------
# PDFs — each inner list item is one page.
# --------------------------------------------------------------------------
PDFS: dict[str, list[str]] = {
    "Acme_HR_Leave_Policy.pdf": [
        """ACME CORP - HUMAN RESOURCES
Leave Policy (HR-POL-004)
Version 3.2, effective 1 January 2026. Owner: People Operations.

1. PURPOSE AND SCOPE
This policy applies to all full-time and part-time employees of Acme Corp.
Part-time employees accrue leave pro rata to their contracted hours.
Contractors are governed by the terms of their individual agreements.

2. ANNUAL LEAVE
2.1 Full-time employees are entitled to 24 working days of paid annual leave
per calendar year, accrued monthly at 2 days per month.
2.2 After five years of continuous service the entitlement increases to
28 working days per calendar year.
2.3 Leave requests of 3 or more consecutive days must be submitted in Workday
at least 10 working days in advance. Shorter requests need 2 working days'
notice. Managers should respond within 3 working days.
2.4 Carry-over: up to 5 unused annual leave days may be carried into the next
calendar year. Carried-over days must be used by 31 March; any carried-over
days still unused on that date are forfeited.
2.5 Unused annual leave is not paid out, except on termination where local law
requires it.""",
        """3. SICK LEAVE
3.1 Employees receive 12 days of paid sick leave per calendar year. Sick leave
does not carry over.
3.2 Absences longer than 3 consecutive working days require a medical
certificate, uploaded in Workday within 5 working days of returning to work.
3.3 Notify your manager before 10:00 local time on the first day of absence.

4. PARENTAL LEAVE
4.1 Primary caregivers receive 26 weeks of fully paid parental leave, to be
taken within 12 months of the birth or adoption.
4.2 Secondary caregivers receive 6 weeks of fully paid parental leave, which
may be taken in up to 3 separate blocks within the first 12 months.
4.3 Eligibility: 6 months of continuous service by the expected date of birth
or adoption placement.
4.4 Phased return: after parental leave an employee may work 60% of their
normal hours at full pay for the first 4 weeks back.""",
        """5. OTHER LEAVE
5.1 Bereavement leave: up to 5 paid days for the death of an immediate family
member, and up to 2 paid days for an extended family member.
5.2 Jury duty and civic duty: paid for the full duration. Provide a copy of
the summons to People Ops.
5.3 Volunteering: 2 paid volunteering days per calendar year under the
Acme Gives Back programme.
5.4 Sabbatical: after 7 years of continuous service, employees may take a
4-week paid sabbatical, once per 7-year period. Sabbaticals require approval
from the department VP.

6. PUBLIC HOLIDAYS
Public holidays follow the local office calendar, published by People Ops each
December for the following year.

7. QUESTIONS
Contact people-ops@acme.example or the HR helpdesk on extension 4400.""",
    ],
    "Acme_Travel_and_Expense_Policy.pdf": [
        """ACME CORP - FINANCE
Travel and Expense Policy (FIN-POL-012)
Version 6.1, effective 1 January 2026. Owner: Finance.

1. PRINCIPLES
Spend company money as if it were your own. Every expense needs a clear
business purpose.

2. BOOKING
2.1 All flights and hotels must be booked through the TravelDesk portal.
2.2 Book at least 14 days in advance for domestic trips and 21 days in advance
for international trips wherever possible.
2.3 Bookings made outside TravelDesk are not reimbursed unless pre-approved by
your manager in writing.

3. AIR TRAVEL CLASS
3.1 Economy class for flights under 6 hours.
3.2 Premium economy is permitted for any single flight segment of 6 hours or
more.
3.3 Business class is only permitted for SVPs and above, or with written CFO
approval.

4. HOTELS
4.1 The standard nightly hotel cap is $250, excluding taxes.
4.2 In high-cost cities the nightly cap is $350. High-cost cities are:
New York, San Francisco, London, Zurich, Singapore and Tokyo.""",
        """5. MEALS AND PER DIEM
5.1 Daily meal allowance (per diem): $60 per day for domestic travel and $90
per day for international travel.
5.2 Alcohol is not reimbursable, except for client entertainment approved in
advance by your manager.
5.3 Client entertainment is capped at $150 per person.

6. GROUND TRANSPORT
6.1 Taxis, ride-hailing and public transport are reimbursable.
6.2 Use of a personal car is reimbursed at $0.67 per mile.
6.3 Rental cars must be compact or intermediate size.

7. RECEIPTS
7.1 An itemised receipt is required for any single expense of $25 or more.
7.2 If a receipt is lost, submit a Missing Receipt Declaration. A maximum of
2 declarations are accepted per quarter.
7.3 In-flight Wi-Fi is reimbursable on flights longer than 3 hours.""",
        """8. SUBMITTING CLAIMS
8.1 Submit expense reports in SpendTrack within 30 days of the expense date.
8.2 Claims older than 90 days are rejected.

9. APPROVALS
9.1 Expense reports up to $2,000 are approved by your manager.
9.2 Reports between $2,000 and $10,000 need department director approval.
9.3 Reports above $10,000 need CFO approval.

10. REIMBURSEMENT
10.1 Approved expenses are paid with the next payroll run, typically within
10 business days of approval.
10.2 Corporate card holders must reconcile their monthly statement in
SpendTrack by the 5th business day of the following month.

11. NOT REIMBURSABLE
Traffic and parking fines, personal travel extensions, hotel minibar charges,
seat or class upgrades bought personally, and travel for spouses or partners.""",
    ],
    "SenseHub_X2_User_Manual.pdf": [
        """SENSEHUB X2 - USER MANUAL
Industrial IoT Gateway. Document SH-X2-UM, revision D.

1. OVERVIEW
The SenseHub X2 is Acme's industrial IoT gateway. It collects data from
wireless sensors and forwards it securely to the Acme Cloud.

2. SPECIFICATIONS
- Sensor capacity: up to 64 wireless sensors.
- Radios: Zigbee 3.0 and Bluetooth Low Energy (BLE) 5.2.
- Uplink: Gigabit Ethernet and Wi-Fi 6. Optional LTE on model X2-L.
- Power: 12-24 V DC, 9 W typical consumption.
- Operating temperature: -10 C to 55 C.
- Humidity: 5% to 90%, non-condensing.
- Enclosure rating: IP54.

3. IN THE BOX
SenseHub X2 gateway, wall-mount bracket, 24 V power supply, two external
antennas, quick start card with pairing code.""",
        """4. INSTALLATION
4.1 Mount the gateway within 30 metres line of sight of the sensors it will
serve. Concrete walls and metal racks reduce range significantly.
4.2 For first boot, connect Ethernet before power. The LED turns solid green
when the gateway is online, which takes about 90 seconds.
4.3 Register the gateway in the Acme Console at console.acme.example using the
8-character pairing code printed on the label.

5. PAIRING SENSORS
5.1 Press the pair button once. The LED blinks blue and pairing mode stays
active for 120 seconds.
5.2 Power on the sensor within that window. Paired sensors appear in the Acme
Console within 1 minute.""",
        """6. LED STATUS CODES
Solid green: online, operating normally.
Blinking green: firmware update in progress. Do not power off.
Solid amber: booting.
Blinking amber: no network or cloud connection. Check the Ethernet cable,
Wi-Fi credentials, and that outbound port 443 is open.
Blinking blue: pairing mode (active for 120 seconds).
Solid red: hardware fault. Contact Acme support; an RMA is likely.
Alternating red and amber: firmware verification failed. Perform a firmware
recovery (section 7.3).""",
        """7. RESETS AND RECOVERY
7.1 Soft reboot: press the reset button once, for less than 2 seconds.
7.2 Factory reset: press and hold the reset button for 15 seconds, until the
LED flashes red three times. A factory reset erases all sensor pairings and
configuration. It does not change the installed firmware version.
7.3 Firmware recovery: hold the reset button while connecting power, and keep
holding for 5 seconds. The gateway boots from its backup firmware image.

8. FIRMWARE UPDATES
Firmware updates install automatically during the maintenance window,
02:00-04:00 local time. Updates can also be started manually from the console.

9. TROUBLESHOOTING
Sensors dropping offline: check the distance to the gateway, radio
interference from other 2.4 GHz equipment, and sensor batteries - replace any
battery below 15%.""",
    ],
    "Acme_Data_Retention_Policy.pdf": [
        """ACME CORP - LEGAL
Data Retention and Classification Policy (LEG-POL-007)
Version 3.0, effective 1 January 2026. Owner: Data Protection Officer.

1. RETENTION SCHEDULE
- Financial records and invoices: 7 years after the end of the fiscal year.
- Employee personnel files: 6 years after employment ends.
- Customer account data: for the duration of the contract plus 90 days, then
  deleted.
- Application logs: 90 days in hot storage, then 1 year in cold archive.
- Security audit logs: 2 years.
- Database backups: 35 days, rolling.
- Recruiting data for unsuccessful candidates: 12 months.
- Support tickets: 3 years.

2. DATA CLASSIFICATION
Every data set is classified as Public, Internal, Confidential or Restricted.
Restricted data, such as payment card data and health information, must never
be stored on laptops or removable media.""",
        """3. DATA SUBJECT REQUESTS
3.1 Verify the requester's identity before acting on any request.
3.2 Access and deletion requests must be completed within 30 days.
3.3 Log every request in PrivacyHub.
3.4 Deleted data ages out of database backups within the 35-day backup
retention window; backups are not edited individually.

4. LEGAL HOLD
A legal hold issued by Legal overrides this schedule. Data under legal hold
must not be deleted until Legal releases the hold.

5. CONTACT
Data Protection Officer (DPO): privacy@acme.example""",
    ],
}

# --------------------------------------------------------------------------
# DOCX — (heading, paragraphs) sections. A paragraph starting with "- " is a
# bullet.
# --------------------------------------------------------------------------
DOCXS: dict[str, tuple[str, list[tuple[str, list[str]]]]] = {
    "Acme_Remote_Work_Policy.docx": (
        "Acme Corp - Remote and Hybrid Work Policy (HR-POL-009)",
        [
            (
                "About this policy",
                [
                    "Version 2.4, effective 1 January 2026. Owner: People Operations.",
                    "This policy explains where and how Acme employees may work.",
                ],
            ),
            (
                "Hybrid working",
                [
                    "Employees assigned to an office work from the office at least 2 days per week.",
                    "Tuesday and Thursday are anchor days: the days when whole teams are expected to be "
                    "on site together for planning, collaboration and team rituals.",
                    "Fully remote roles must be approved by the department VP and People Ops.",
                    "Core hours, when everyone should be available for meetings, are 10:00 to 15:00 "
                    "local time.",
                ],
            ),
            (
                "Work From Anywhere (WFA)",
                [
                    "Employees may take up to 20 Work From Anywhere (WFA) days per calendar year, working "
                    "from a location outside their home country.",
                    "A single WFA period may not exceed 10 consecutive working days.",
                    "WFA days are working days. They do not count against annual leave.",
                    "Request WFA days in Workday at least 15 working days in advance. Requests need approval "
                    "from your manager and from the Global Mobility team, who check tax and immigration rules.",
                ],
            ),
            (
                "Equipment and allowances",
                [
                    "- One-time home office stipend of $500, claimed through SpendTrack within your first "
                    "90 days.",
                    "- Monthly internet allowance of $40, paid through payroll.",
                    "- A laptop and one external monitor are provided by IT.",
                ],
            ),
            (
                "Security when working remotely",
                [
                    "Use the company VPN on any public or shared network.",
                    "Never work with Restricted data in public spaces such as cafes, trains or airports.",
                ],
            ),
        ],
    ),
    "Acme_Employee_Onboarding_SOP.docx": (
        "Acme Corp - Employee Onboarding SOP (OPS-SOP-002)",
        [
            (
                "About this SOP",
                [
                    "Version 1.9, effective 1 March 2026. Owner: People Operations.",
                    "Roles involved: hiring manager, People Ops, IT, and the onboarding buddy.",
                ],
            ),
            (
                "Before the start date",
                [
                    "- IT creates the new hire's accounts 5 business days before the start date.",
                    "- IT ships the laptop so that it arrives at least 3 business days before the start date.",
                    "- The hiring manager assigns an onboarding buddy one week before the start date. The buddy "
                    "must be on the same team and have at least 6 months of tenure.",
                ],
            ),
            (
                "Onboarding Readiness Board (ORB)",
                [
                    "The ORB is a weekly Monday meeting of People Ops and IT that reviews every starter joining "
                    "in the next three weeks. Any starter flagged red on the ORB has their start date "
                    "re-confirmed with the hiring manager.",
                ],
            ),
            (
                "Day one and week one",
                [
                    "Day one starts with a welcome session at 09:30 local time.",
                    "Security awareness training is mandatory and must be completed within the first 5 working "
                    "days. Access to production systems stays blocked until it is completed.",
                    "Benefits enrolment must be completed within 30 days of the start date.",
                ],
            ),
            (
                "30-60-90 plan and probation",
                [
                    "The hiring manager agrees a 30-60-90 day plan with the new hire by the end of week two, "
                    "with check-ins at day 30, day 60 and day 90.",
                    "The probation period is 90 days for all roles. A manager may extend probation once, by "
                    "up to 60 days, with People Ops approval.",
                ],
            ),
        ],
    ),
    "Acme_Performance_Review_Process.docx": (
        "Acme Corp - Performance Review Process (HR-PRC-003)",
        [
            (
                "Review cycles",
                [
                    "Version 3.0, effective 1 January 2026. Owner: People Operations.",
                    "Acme runs two review cycles each year: a mid-year review in April and the annual review "
                    "in October.",
                    "Each cycle includes a self-review, peer feedback from 3 to 5 peers, and a manager review.",
                ],
            ),
            (
                "Rating scale",
                [
                    "- 1: Below expectations",
                    "- 2: Partially meets expectations",
                    "- 3: Meets expectations",
                    "- 4: Exceeds expectations",
                    "- 5: Outstanding",
                ],
            ),
            (
                "Calibration, merit and promotion",
                [
                    "Department calibration sessions take place within 2 weeks after manager reviews close.",
                    "Merit increases take effect on 1 January and are based on the October rating.",
                    "Promotion nominations are only accepted in the October cycle.",
                ],
            ),
            (
                "Performance Improvement Plan (PIP)",
                [
                    "A Performance Improvement Plan (PIP) lasts 60 days. It sets written, measurable goals and "
                    "includes check-ins every two weeks.",
                    "The employee may ask for a People Ops partner to attend PIP meetings.",
                    "Employees on a PIP are not eligible for promotion in that cycle.",
                ],
            ),
        ],
    ),
    "Acme_Benefits_Overview.docx": (
        "Acme Corp - Employee Benefits Overview 2026",
        [
            (
                "Health",
                [
                    "Acme pays 90% of the health insurance premium for employees and 75% for dependants. "
                    "Coverage starts on the first day of employment. Dental and vision cover are included.",
                    "The Employee Assistance Program (EAP) offers free, confidential counselling: up to 6 "
                    "sessions per issue per year.",
                ],
            ),
            (
                "Retirement",
                [
                    "In the US, Acme matches 100% of 401(k) contributions up to 4% of base salary. Other "
                    "countries follow local retirement plans.",
                ],
            ),
            (
                "Learning budget",
                [
                    "Every employee has a learning budget of $1,500 per calendar year. It can be used for "
                    "courses, certifications, books and conferences.",
                    "Spending needs manager approval and is claimed in SpendTrack under the Learning category.",
                    "Unused learning budget does not roll over to the next year.",
                ],
            ),
            (
                "Wellness",
                [
                    "A wellness allowance of $50 per month covers gym memberships and fitness apps. It is "
                    "reimbursed quarterly.",
                ],
            ),
            (
                "Employee referral bonus",
                [
                    "- $3,000 for a successful engineering hire.",
                    "- $1,500 for a successful hire in any other role.",
                    "The bonus is paid after the referred hire completes 90 days of employment.",
                ],
            ),
        ],
    ),
}


def write_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)  # A4
        rect = pymupdf.Rect(56, 56, 539, 786)
        overflow = page.insert_textbox(rect, text, fontsize=10.5, fontname="helv", lineheight=1.35)
        if overflow < 0:
            raise ValueError(f"{path.name}: text overflows a page, split it into another page")
    doc.save(path)
    doc.close()


def write_docx(path: Path, title: str, sections: list[tuple[str, list[str]]]) -> None:
    doc = DocxDocument()
    doc.add_heading(title, level=0)
    for heading, paragraphs in sections:
        doc.add_heading(heading, level=1)
        for para in paragraphs:
            if para.startswith("- "):
                doc.add_paragraph(para[2:], style="List Bullet")
            else:
                doc.add_paragraph(para)
    doc.save(path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, pages in PDFS.items():
        write_pdf(OUT_DIR / name, pages)
        print(f"wrote {name} ({len(pages)} pages)")
    for name, (title, sections) in DOCXS.items():
        write_docx(OUT_DIR / name, title, sections)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
