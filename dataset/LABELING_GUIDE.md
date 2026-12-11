# Dataset Labeling Guide

Label each ticket by the **primary department or service that must act**, not only by the location or software named in the request.

| Category | Route here when the main issue concerns | Examples |
|---|---|---|
| `academics` | Courses, classes, faculty, attendance decisions, examinations, assessment, grades, academic advising, and project supervision | Missing internal marks; exam clash; elective change; project review reschedule |
| `hostel` | Accommodation, room allocation, mess, housekeeping, warden permissions, resident conduct, and physical hostel facilities | Water leak; room change; mess hygiene; late-entry approval |
| `technical_support` | Devices, software, account access, networks, authentication, portals, LMS/ERP malfunctions, printers, projectors, and other technical faults | Wi-Fi failure in a hostel; broken card reader; email login failure; portal error |
| `administration` | Fees, payments, refunds, official records, identity cards, certificates, admissions, scholarships, and document processing | Fee receipt correction; duplicate ID card; scholarship verification; transcript request |

## Boundary rules

- A hostel location does not automatically make a ticket `hostel`: Wi-Fi, authentication, and access-control device failures are `technical_support`.
- Mentioning ERP or a portal does not automatically make a ticket `technical_support`: a fee reconciliation, certificate, refund, or official-record correction is `administration` unless the core issue is a technical failure.
- A request about a course, assessment, exam, attendance decision, or faculty action is `academics`; a technical fault in the system used to submit it is `technical_support`.
- Requests that genuinely require more than one department, or whose primary action is unclear, should be flagged for manual review rather than forced into a confident route.

The final CSV includes a `source` column for auditability. Do not use this column as a model input feature.
