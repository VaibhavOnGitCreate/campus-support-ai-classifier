"""Reproducibly expand the student-support dataset by 1,000 examples per class.

The seed phrase banks are hand-authored, domain-specific synthetic scenarios.
This script preserves the original 448-row dataset, creates 4,000 new labelled
examples, separates ambiguous/out-of-domain evaluation cases, and writes a
scenario-group sidecar so related synthetic variants can be kept together in a
leakage-resistant train/test split.

Run from the repository root:
    python dataset/generate_dataset.py
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
MAIN_PATH = DATA_DIR / "support_tickets.csv"
ORIGINAL_PATH = DATA_DIR / "original_student_support_tickets.csv"
GROUPS_PATH = DATA_DIR / "ticket_groups.csv"
AMBIGUOUS_PATH = DATA_DIR / "ambiguous_test_cases.csv"
IRRELEVANT_PATH = DATA_DIR / "irrelevant_test_cases.csv"
REPORT_PATH = DATA_DIR / "dataset_quality_report.json"

RANDOM_SEED = 42007
NEW_PER_CATEGORY = 1000
CATEGORIES = ["academics", "hostel", "technical_support", "administration"]
SOURCE_NAME = "synthetic_expansion_v1"
NEAR_DUPLICATE_THRESHOLD = 0.985  # conservative character n-gram cosine threshold


def S(name: str, *claims: str) -> dict[str, Any]:
    return {"name": name, "claims": list(claims)}


# Slot pools create meaningful variations (course names, locations, systems,
# dates, devices, offices, etc.) instead of merely changing student names.
COMMON_SLOTS = {
    "course": [
        "Data Structures", "Discrete Mathematics", "Digital Logic Design",
        "Operating Systems", "Database Management", "Engineering Mathematics",
        "Computer Networks", "Signals and Systems", "Microprocessors",
        "Software Engineering", "Probability and Statistics", "Java Programming",
        "Computer Architecture", "Communication Skills", "Machine Learning",
        "Physics", "Chemistry", "Data Science", "Compiler Design",
        "Artificial Intelligence", "Object Oriented Programming", "Control Systems",
    ],
    "other_course": [
        "Database Management", "Computer Networks", "Engineering Mathematics",
        "Digital Logic Design", "Operating Systems", "Software Engineering",
        "Probability and Statistics", "Microprocessors", "Machine Learning",
        "Communication Skills", "Computer Architecture", "Data Structures",
    ],
    "day": [
        "Monday morning", "Tuesday afternoon", "Wednesday", "Thursday's second lecture",
        "Friday's tutorial", "the 8 a.m. slot", "the first lab slot", "the post-lunch lecture",
        "the last period on Monday", "the Wednesday practical", "the Friday morning session",
    ],
    "term": [
        "first year", "second year", "third semester", "fourth semester", "odd semester",
        "even semester", "current term", "final semester", "the present academic year",
    ],
    "assessment": [
        "mid-semester test", "quiz", "internal assessment", "lab practical",
        "end-semester exam", "viva", "class test", "project review", "unit test",
        "continuous assessment", "practical examination",
    ],
    "assignment": [
        "case-study assignment", "weekly problem set", "lab record", "design report",
        "research summary", "group presentation", "coding exercise", "technical report",
        "tutorial submission", "mini-project report",
    ],
    "section": ["A", "B", "C", "D", "the morning batch", "the afternoon batch", "the second tutorial group"],
    "period": ["three days", "the past week", "ten working days", "the start of this month", "the previous review cycle", "several weeks"],
    "semester": ["semester 1", "semester 2", "semester 3", "semester 4", "semester 5", "semester 6", "the current semester"],
    "lab_course": [
        "Programming Lab", "Physics Laboratory", "Digital Systems Lab", "Electronics Lab",
        "Database Lab", "Networks Lab", "Microprocessor Lab", "Chemistry Practical",
        "Project Lab", "Communication Skills Lab",
    ],
    "project": ["capstone project", "mini project", "semester project", "design project", "research project", "team project"],
    "project_stage": ["proposal", "first progress", "mid-term", "final demonstration", "viva", "review-board"],
    "research_area": ["the literature review", "the methodology chapter", "the implementation section", "the final report", "the results chapter"],
    "deadline": ["the add/drop deadline", "the next assessment week", "the project submission date", "the end of this month", "the examination registration window"],
}

ACADEMIC_CLAIMS = [
    S("attendance_absence", "My attendance for {course} on {day} is marked absent even though I attended the class.", "The register for {course} on {day} does not show the lecture I was present for."),
    S("attendance_percentage", "The attendance percentage for {course} is lower than the classes I actually missed would explain.", "My attendance total in {course} does not match the individual class records for {semester}."),
    S("internal_marks_missing", "The {assessment} marks for {course} are missing from the internal assessment summary.", "The faculty has not entered my {assessment} score for {course} in the semester marks record."),
    S("marks_discrepancy", "The score entered for my {assessment} in {course} differs from the marks written on my evaluated paper.", "My returned {assessment} sheet for {course} shows a different score from the academic grade record."),
    S("assignment_evaluation", "My {assignment} for {course} was submitted, but its academic evaluation has not been recorded.", "The faculty has not marked my {assignment} for {course} as evaluated."),
    S("assignment_deadline_clash", "The deadline for the {assignment} in {course} overlaps with another compulsory academic submission.", "Two course instructors have scheduled the {assignment} and another assessment for the same deadline."),
    S("revaluation_status", "My revaluation request for {course} has not received a decision after {period}.", "I submitted the answer script for rechecking in {course}, but the academic result is still unchanged after {period}."),
    S("rechecking_communication", "The rechecking outcome for my {assessment} in {course} has not been communicated to our section.", "I have not received the academic review result for the {assessment} held in {course}."),
    S("timetable_overlap", "The timetable places {course} and {other_course} in overlapping class slots.", "My registered timetable schedules {course} at the same time as {other_course}."),
    S("lab_slot_conflict", "My allocated slot for {lab_course} clashes with the compulsory lecture for {course}.", "The laboratory timetable for {lab_course} overlaps with another required class in {other_course}."),
    S("project_guide_allocation", "I still have not been assigned a project guide for the {project_stage} review of our {project}.", "Our group has no faculty supervisor listed for the {project} before the {project_stage} review."),
    S("project_rubric", "The evaluation rubric for the {project} has not been shared with our group before the {project_stage} review.", "We have not been told the academic criteria that will be used to assess our {project}."),
    S("faculty_feedback", "The faculty feedback for my {assessment} in {course} is missing, so I cannot understand the awarded marks.", "I received a score for the {assessment} in {course}, but no academic comments explaining the evaluation."),
    S("practical_marks", "My practical marks for {lab_course} are lower than the score recorded on the signed lab sheet.", "The final grade entry for {lab_course} does not match the marks on my evaluated practical record."),
    S("result_component_missing", "The result for the {assessment} in {course} is not included in the published semester result.", "My published grade for {course} appears to exclude the completed {assessment}."),
    S("elective_approval", "The department has not confirmed whether {course} can be selected as an elective for {semester}.", "I need academic approval to choose {course} as an open elective in the next term."),
    S("tutorial_change", "My request to move to another tutorial section for {course} has not been reviewed.", "I asked to change my {course} tutorial group from section {section}, but the academic allocation remains unchanged."),
    S("additional_course", "I need approval to take an additional course alongside {course} during {semester}.", "My request for an extra academic credit in addition to {course} is awaiting faculty approval."),
    S("prerequisite_review", "The prerequisite for {course} is being treated as incomplete even though I passed the required course.", "My academic eligibility for {course} needs review because the prerequisite credit is not being recognised."),
    S("syllabus_scope", "The syllabus outline for {course} does not identify which units are included in the next {assessment}.", "Our class has received conflicting academic guidance about the examinable topics for {course}."),
    S("lecture_plan_change", "The lecture plan for {course} has changed, but the replacement class schedule has not been announced.", "Our instructor revised the teaching plan for {course} without confirming the new lecture dates."),
    S("assessment_weightage", "The instructor has not clarified the assessment weightage for {course} before the next internal test.", "I need the academic breakdown of how quizzes, assignments, and exams contribute to the final grade in {course}."),
    S("assignment_extension", "My request for an extension on the {assignment} in {course} has not received an academic response.", "I submitted a reason for extra time on the {assignment}, but the course faculty has not confirmed the decision."),
    S("assessment_date_conflict", "The date for the {assessment} in {course} overlaps with another university-approved academic activity.", "Two compulsory academic events have been scheduled at the same time for my {semester} batch."),
    S("back_paper_schedule", "The back-paper examination schedule for {course} has not been announced to our batch.", "Students registered for the supplementary {course} paper still do not have a confirmed exam date."),
    S("viva_allocation", "The practical examination panel for {lab_course} has not confirmed our viva allocation.", "Our group has not received its academic viva slot for {lab_course} before the practical examination."),
    S("course_withdrawal", "My course withdrawal request for {course} needs academic approval before {deadline}.", "I applied to withdraw from {course}, but the department has not reviewed the academic request."),
    S("credit_count", "The credit count assigned to {course} does not match the published curriculum structure for {semester}.", "My academic study plan shows an incorrect number of credits for {course}."),
    S("internship_evaluator", "My internship project has not been assigned an academic evaluator for the {semester} review.", "I need a faculty evaluator for the internship work that counts toward my academic credits."),
    S("dissertation_feedback", "My supervisor has not provided feedback on the {research_area} of my dissertation.", "The academic review of my {research_area} is still pending even though I shared the draft earlier."),
    S("attendance_relaxation", "The approved attendance relaxation for {course} has not been reflected in the faculty register.", "The department approved my attendance consideration, but the academic percentage still shows the old figure."),
    S("tutorial_group_wrong", "I was placed in the wrong tutorial group for {course}, which conflicts with my registered academic timetable.", "My allocated section for {course} is not the group approved in my course registration."),
    S("lab_experiment_list", "The experiment list for {lab_course} differs from the syllabus shared at the start of the semester.", "Our lab instructor has not clarified which practical exercises are required for {lab_course}."),
    S("quiz_attendance", "My {assessment} was marked absent even though I completed it during the scheduled {course} class.", "The academic record does not show my participation in the in-class {assessment} for {course}."),
    S("resubmitted_assignment", "The marks for my resubmitted {assignment} in {course} have not been reassessed.", "I corrected the {assignment} as requested, but the revised academic score has not been entered."),
    S("mentor_allocation", "The department has not announced the faculty mentor allocation for {semester}.", "I still do not know which academic mentor has been assigned to my section for this term."),
    S("elective_guidance", "I need academic guidance on choosing between {course} and {other_course} for my elective credits.", "The department has not clarified how {course} and {other_course} fit into my degree plan."),
    S("project_review_clash", "The {project_stage} review date for our {project} conflicts with the deadline for {course}.", "Our project panel has scheduled a review at the same time as a compulsory course assessment."),
    S("grade_sheet_error", "The recorded grade for {course} differs from the final score on the signed result sheet.", "My semester grade for {course} appears to have been calculated using an incorrect academic score."),
    S("cancelled_lecture", "A class cancellation for {course} was not communicated, and no replacement lecture has been scheduled.", "Our batch missed the announced {course} session and still has no academic plan for covering the topic."),
]

HOSTEL_SLOTS = {
    "block": ["A Block", "B Block", "C Block", "North Hostel", "South Hostel", "the girls' residence", "the boys' residence", "the postgraduate hostel", "the east wing", "the west wing"],
    "room": ["room 104", "room 212", "room 305", "room 418", "room 507", "room 116", "room 223", "room 309", "room 427", "the second-floor corridor"],
    "floor": ["ground floor", "first floor", "second floor", "third floor", "fourth floor", "top floor"],
    "time": ["before 7 a.m.", "during the evening rush", "after 10 p.m.", "between classes", "throughout the night", "on weekend mornings", "during the lunch period"],
    "facility": ["common bathroom", "laundry room", "study hall", "dining hall", "common room", "water cooler", "stairwell", "corridor", "recreation room"],
    "days": ["two days", "the past week", "several mornings", "the last three nights", "more than a week", "the weekend", "the previous maintenance visit"],
}

HOSTEL_CLAIMS = [
    S("water_supply", "The water supply in {block} is interrupted {time} and residents cannot follow their normal routine.", "There has been no running water in {room} {time} for {days}."),
    S("hot_water", "The hot-water system serving {block} is not working {time}.", "Residents on the {floor} of {block} have had no hot water for {days}."),
    S("washroom_leak", "A pipe is leaking in the {facility} near {room} and water is spreading across the floor.", "The washroom plumbing outside {room} keeps leaking and the floor remains wet."),
    S("flush_fault", "The toilet flush in the {facility} of {block} is not refilling after use.", "Several flush units on the {floor} of {block} are blocked or not working."),
    S("room_light", "The ceiling light in {room} keeps flickering and goes dark without warning.", "The main light in {room} has stopped working, leaving the room poorly lit at night."),
    S("fan_fault", "The ceiling fan in {room} makes a loud noise and wobbles when switched on.", "The fan in {room} no longer runs at a steady speed and needs a maintenance check."),
    S("air_conditioner", "The air conditioner in {room} is running but does not cool the room.", "The AC unit assigned to {room} leaks water and has not cooled the room for {days}."),
    S("socket_fault", "An electrical socket in {room} is loose and sparks when a charger is connected.", "The power outlet near the study table in {room} becomes hot during use."),
    S("door_lock", "The lock on the main door of {room} does not latch properly from the outside.", "The door handle and locking mechanism in {room} are damaged and the room cannot be secured."),
    S("window_damage", "The window latch in {room} is broken and the window opens during strong wind.", "Rainwater enters {room} because the window frame no longer closes fully."),
    S("mattress", "The mattress provided in {room} is torn and the exposed padding makes it uncomfortable to use.", "The hostel mattress in {room} has sagged badly and needs replacement."),
    S("furniture", "The study chair supplied with {room} has a broken leg and is unsafe to sit on.", "The desk in {room} is missing a drawer and the assigned furniture inventory is incomplete."),
    S("housekeeping", "The housekeeping team has skipped the washroom near {room} for {days}.", "The corridor outside {room} has not been cleaned during the scheduled hostel housekeeping rounds."),
    S("laundry_delay", "Clothes collected from the laundry room in {block} have not been returned after {days}.", "The hostel laundry counter has misplaced the bag collected from {room} and has not given an update."),
    S("mess_food_quality", "The food served in the {block} dining hall has repeatedly been undercooked this week.", "The dinner provided at the hostel mess has been cold by the time residents are served."),
    S("mess_timing", "The dining hall in {block} closes before the published dinner time {time}.", "The hostel mess serving schedule does not match the timing displayed on the notice board."),
    S("meal_option", "The approved meal option for residents with dietary requirements is not being provided in {block}.", "The hostel mess has not followed the meal arrangement confirmed for my room group."),
    S("drinking_water", "The drinking-water purifier near the {floor} of {block} is dispensing water with an unusual smell.", "The water cooler in the {facility} is leaking and residents have no clean drinking-water point nearby."),
    S("pest_problem", "Mosquitoes and insects are entering {room} through gaps around the window.", "There is a recurring pest problem around the {facility} in {block}, especially {time}."),
    S("noise", "Loud music from nearby rooms in {block} continues {time} and makes it difficult to rest.", "Repeated noise in the corridor outside {room} is disturbing residents during the hostel quiet hours."),
    S("roommate_issue", "My roommate and I have conflicting sleep schedules in {room} and need help resolving the arrangement.", "A continuing disagreement with my roommate is affecting the shared use of {room}."),
    S("room_change", "My request to move from {room} to another room in {block} has not been reviewed.", "I need a room change because the current accommodation in {block} does not meet the approved arrangement."),
    S("room_allocation", "The room number assigned to me in {block} is already occupied by another resident.", "My hostel allotment lists {room}, but the room inventory shows a different student assigned there."),
    S("late_entry", "I need the warden to review a late-entry request for {block} because my academic activity ends {time}.", "The hostel office has not clarified the approval process for returning to {block} after the usual entry time."),
    S("visitor_permission", "My parents are visiting {block} this weekend, but I have not received confirmation of the visitor permission process.", "The hostel visitor register does not explain where guests should wait when visiting {room}."),
    S("lift_fault", "The lift in {block} has been out of service for {days}, leaving residents to use the stairs.", "The hostel elevator stops between floors and needs inspection before residents use it again."),
    S("drainage", "A drain near the entrance of {block} is overflowing and producing a strong smell.", "Wastewater is collecting outside the {facility} and has not been cleared for {days}."),
    S("fire_equipment", "The fire extinguisher cabinet on the {floor} of {block} is empty and needs attention.", "The emergency exit near {room} is obstructed by stored hostel furniture."),
    S("common_room_tv", "The television in the {facility} of {block} has sound but no picture.", "The common-room remote and display in {block} have not worked since the last maintenance visit."),
    S("study_hall", "The hostel study hall in {block} is locked during its published opening hours {time}.", "Residents cannot use the shared study space because the key is unavailable at the hostel desk."),
    S("generator", "The backup power supply in {block} does not start during electricity cuts.", "Power failures in {block} are not being covered by the hostel generator for {days}."),
    S("cleaning_request", "My room-cleaning request for {room} has remained pending for {days}.", "The housekeeping register shows {room} as serviced, but the room has not been cleaned."),
    S("water_cooler", "The water cooler in the {floor} corridor of {block} is not cooling drinking water.", "The dispenser beside {room} has stopped dispensing water and the service label is overdue."),
    S("shower_pressure", "The shower in the {facility} of {block} has very low water pressure {time}.", "Residents on the {floor} are unable to use the shared shower because the supply is weak."),
    S("corridor_light", "The corridor lights outside {room} remain off after sunset.", "Several lights on the {floor} of {block} are not working and the passage is dark at night."),
    S("waste_collection", "Waste bins near the {facility} in {block} have not been emptied for {days}.", "Garbage is accumulating outside {room} because the hostel collection round is being missed."),
    S("gate_register", "The visitor entry register at the gate of {block} has incorrect details for a recent visit.", "The security desk at {block} is not recording guest arrivals consistently during busy periods."),
    S("warden_response", "I have reported a room-maintenance issue to the hostel desk, but no one has acknowledged it after {days}.", "My request to the warden about the accommodation arrangement in {block} is still unanswered."),
    S("room_inventory", "The inventory sheet for {room} lists a cupboard that was not provided when I moved in.", "A study table listed in the handover inventory for {room} is missing from the room."),
    S("pest_control", "The pest-control treatment scheduled for {block} has not taken place this month.", "Residents in {room} are still seeing insects after the hostel's announced pest-control visit was missed."),
]

TECH_SLOTS = {
    "service": ["student ERP", "learning management system", "university email", "campus Wi-Fi", "digital library", "student mobile app", "online examination portal", "campus VPN", "helpdesk portal", "attendance application", "student dashboard", "library catalogue"],
    "device": ["Windows laptop", "Android phone", "lab desktop", "library workstation", "personal tablet", "MacBook", "computer in Lab 2", "classroom computer"],
    "browser": ["Chrome", "Edge", "Firefox", "the mobile browser", "Safari", "Chrome on Android"],
    "location": ["the engineering computer lab", "the library workstation area", "the seminar hall", "the hostel network", "the classroom podium", "the campus network"],
    "time": ["since yesterday", "after the latest update", "during peak hours", "for the past two days", "after the password reset", "throughout this week"],
    "filetype": ["PDF", "DOCX", "PPTX", "CSV", "ZIP", "image"],
}

TECH_CLAIMS = [
    S("erp_login", "The {service} displays a server error when I sign in from my {device}.", "I cannot open the {service} because the login page returns an error in {browser}."),
    S("lms_logout", "The learning management system logs me out whenever I open a course page.", "My LMS session expires repeatedly while I am viewing lecture material on my {device}."),
    S("wifi_disconnect", "The {location} Wi-Fi connection disconnects every few minutes {time}.", "My device connects to campus Wi-Fi but loses internet access whenever I move between buildings."),
    S("hostel_wifi_auth", "The hostel Wi-Fi authentication page keeps returning to the sign-in screen after I enter my credentials.", "I receive a connection error on the hostel network even though my student account is active."),
    S("email_sync", "My university email is not syncing on my {device}, so new messages do not appear in the inbox.", "Messages sent to my student email arrive on the web but not in the mail application on my phone."),
    S("mfa_code", "The two-factor authentication code for the {service} is rejected even when I enter it immediately.", "The university login sends an authentication code, but the verification page says the code is invalid."),
    S("password_reset", "The password reset link for my university account shows an expired-link error as soon as I open it.", "I cannot complete the student account password reset because the reset page keeps loading without saving the new password."),
    S("account_lock", "My university account is locked even though I have entered the correct password.", "The sign-in service has blocked my student account after one unsuccessful attempt and will not unlock it."),
    S("blank_page", "The {service} opens to a blank page after I sign in through {browser}.", "The student dashboard loads its header but none of the account information appears on my {device}."),
    S("file_upload", "The {service} rejects my {filetype} upload even though the file is within the stated size limit.", "A file upload to the university portal stops at the final step and displays an unexpected error."),
    S("hall_ticket_download", "The online examination portal shows a download error when I request my hall ticket.", "I can sign in to the examination site, but the hall-ticket PDF never downloads to my {device}."),
    S("printer_queue", "The printer queue in {location} remains stuck and none of the submitted jobs are printed.", "The lab printer is detected by the computer, but every print job stays in the pending queue."),
    S("lab_pc_boot", "The workstation in {location} does not complete its startup sequence.", "A desktop in the computer lab powers on but stops at a black screen before the operating system loads."),
    S("keyboard_device", "The computer in {location} does not detect the connected keyboard or mouse.", "The USB ports on my assigned lab desktop are not recognising input devices."),
    S("projector", "The projector connected to the classroom computer is not detected by the display settings.", "The seminar hall presentation screen shows no signal even though the projector is powered on."),
    S("software_install", "I cannot install the approved engineering software on my {device} because the installer reports a permissions error.", "The software package provided for the lab course stops during installation on the assigned workstation."),
    S("license_expired", "The software licence on the lab computer has expired and the application will not open.", "The engineering lab application reports that its campus activation key is invalid."),
    S("vpn_disconnect", "The campus VPN disconnects repeatedly when I access the university intranet from my {device}.", "I can authenticate to the institute VPN, but the connection drops before internal resources open."),
    S("dns_failure", "The campus network is connected, but DNS lookup failures prevent university websites from opening.", "Several approved university services return a name-resolution error on the campus network."),
    S("certificate_warning", "{browser} displays a security-certificate warning when I open the official {service} website.", "The university website certificate is reported as invalid on more than one device."),
    S("mobile_app_crash", "The student mobile app closes unexpectedly whenever I open the profile section on my {device}.", "The university application freezes on its loading screen after the latest app update."),
    S("attendance_scanner", "The QR attendance scanner in {location} does not recognise valid student codes.", "The attendance application records an error every time the classroom scanner reads my ID code."),
    S("biometric_reader", "The biometric reader at the laboratory entrance fails to recognise registered student fingerprints.", "The access-control terminal displays a device error when students try to authenticate."),
    S("digital_library", "The digital library denies access to journal articles even after I sign in with my student account.", "The university e-library search page returns an error whenever I open a full-text resource."),
    S("helpdesk_submit", "The helpdesk portal displays a submission error after I complete all required fields.", "I can fill in the support form, but pressing submit does not create a ticket or show a reference number."),
    S("exam_browser", "The secure online examination browser fails to launch on my {device}.", "The examination software closes during its system check before the test can begin."),
    S("browser_compatibility", "The {service} works in one browser but displays a broken layout in {browser}.", "Buttons on the university service page do not respond when I use {browser} on my {device}."),
    S("profile_save", "Changes to my student profile disappear after I press save in the {service}.", "The portal confirms that my profile was updated, but the old information appears again after I sign in."),
    S("email_quota", "My university email reports that the mailbox is full even after I deleted large attachments.", "The student mail service does not update its storage usage after old messages are removed."),
    S("network_bandwidth", "The connection in {location} becomes extremely slow whenever several students use it together.", "Large files and lecture streams repeatedly time out on the campus network during busy periods."),
    S("lab_internet", "The workstation in {location} connects to the local network but cannot reach external websites.", "Internet access is unavailable on multiple lab desktops even though the network cable is connected."),
    S("report_export", "The {service} gives an error when I export my attendance report as a PDF.", "The download option on the student dashboard produces an empty file instead of the requested report."),
    S("qr_scanner", "The QR-code scanner inside the student mobile app does not recognise the event registration code.", "The campus app opens its camera but fails to read valid QR codes on my {device}."),
    S("lecture_audio", "The online lecture platform has no audio even though the video and internet connection are working.", "My microphone permission is enabled, but the virtual classroom cannot detect the device input."),
    S("smart_classroom_audio", "The microphone in {location} produces feedback and the classroom speakers keep cutting out.", "The smart-classroom audio console does not transmit the instructor's voice to the room speakers."),
    S("printer_driver", "The printer driver on the lab workstation is missing after the computer was reimaged.", "The shared printer is visible on the network, but the lab computers report a driver installation error."),
    S("website_timeout", "The official university website times out before the home page finishes loading.", "Requests to the institute website keep returning a gateway timeout from the campus network."),
    S("payment_gateway", "The university payment gateway returns a technical error before the transaction confirmation page opens.", "The fee-payment page freezes during the payment step and does not return a transaction reference."),
    S("otp_delivery", "The student app does not deliver the one-time password needed to verify my registered phone number.", "The login OTP arrives after it has expired, so I cannot complete authentication on the university app."),
    S("cloud_storage", "The university cloud drive will not synchronise the folder shared by my project group.", "Files uploaded to the campus cloud storage remain stuck in the pending-sync state on my {device}."),
]

ADMIN_SLOTS = {
    "document": ["bonafide certificate", "fee receipt", "official transcript", "migration certificate", "provisional degree certificate", "student identity card", "enrollment letter", "no-objection certificate", "character certificate", "education-loan statement", "transfer certificate", "conduct certificate"],
    "office": ["registrar's office", "accounts section", "admissions office", "scholarship desk", "student records counter", "administration office", "document verification desk"],
    "term": ["this semester", "the current academic year", "the recent admission cycle", "my final semester", "the scholarship renewal period"],
    "period": ["five working days", "two weeks", "the last month", "the previous approval cycle", "several working days", "the announced processing period"],
    "purpose": ["an education loan application", "a passport appointment", "an internship application", "a government scholarship", "a bank verification process", "a higher-study application", "a visa application"],
    "amount": ["the first instalment", "the examination fee", "the hostel charge", "the caution deposit", "the tuition fee", "the laboratory fee"],
}

ADMIN_CLAIMS = [
    S("id_card_issue", "I have not received my student identity card for {term} even though my admission is confirmed.", "The administration desk has not issued the ID card requested during the joining process."),
    S("duplicate_id", "I need a duplicate student identity card because the original was damaged and the replacement request is pending.", "My application for a replacement ID card has not been acknowledged by the student records office."),
    S("name_correction", "My name is misspelled in the official university student record and needs a formal correction.", "The spelling of my name on the university-issued {document} is different from my supporting identity proof."),
    S("dob_correction", "The date of birth in my admission record is incorrect and needs to be corrected against my certificate.", "My student file contains the wrong date of birth, although I submitted the correct proof at admission."),
    S("address_update", "The university record still shows my previous permanent address after I submitted the updated proof.", "I requested an address change through the {office}, but the official student profile has not been amended."),
    S("guardian_name", "My parent's name is incorrectly entered in the official student record for {term}.", "The guardian name printed on my university document does not match the submitted identity documents."),
    S("bonafide", "I need a bonafide certificate for {purpose}, but the {office} has not confirmed my request.", "My application for a bonafide certificate is still awaiting an official acknowledgement from the university."),
    S("enrollment_letter", "The university has not issued my enrollment confirmation letter for {term}.", "I need an official enrollment-status letter, but the student records counter has not processed the request."),
    S("transcript", "My official transcript request for {purpose} has remained pending beyond the stated processing period.", "The registrar has not released the sealed academic transcript requested for my application."),
    S("migration_certificate", "I applied for a migration certificate, but the {office} has not provided a collection date.", "My migration certificate application has shown no administrative progress for {period}."),
    S("provisional_degree", "My provisional degree certificate has not been issued even though the final result is published.", "I need the university to release my provisional degree document for {purpose}."),
    S("degree_delivery", "The original degree certificate has not reached the collection counter after the convocation process.", "My degree certificate dispatch status has not been updated by the administration office."),
    S("transfer_certificate", "The university has not issued my transfer certificate after the approved withdrawal from the programme.", "My request for a transfer certificate is waiting for the required administrative signature."),
    S("character_certificate", "I submitted a request for a character certificate for {purpose}, but no document has been issued.", "The administration office has not confirmed when my character certificate will be ready for collection."),
    S("conduct_certificate", "My conduct certificate application is pending with the {office} despite the form being complete.", "I need an official conduct certificate for {purpose}, but the application has not moved to approval."),
    S("scholarship_verification", "The institute verification for my scholarship application is still pending for {term}.", "The scholarship desk has not stamped or approved the documents I submitted for the current renewal cycle."),
    S("scholarship_status", "My scholarship disbursement status has not been updated even though the approved list includes my name.", "The amount for my university scholarship has not been credited, and the administration office has not shared a status."),
    S("refund", "My approved fee refund has not been credited after the cancellation was processed by the university.", "The accounts section has not shared an update on the refund request submitted for {term}."),
    S("caution_deposit", "My caution deposit refund is still pending after I completed the required hostel and library clearance.", "The university has not returned the refundable security deposit after my course completion."),
    S("installment_approval", "My request to pay {amount} in instalments is awaiting approval from the accounts section.", "I submitted the fee-installment application before the due date, but the office has not confirmed the decision."),
    S("loan_noc", "I need a university no-objection certificate for {purpose}, but the accounts office has not issued it.", "The NOC required by my education-loan provider is still awaiting an official university signature."),
    S("fee_structure_letter", "The bank has asked for a stamped fee-structure letter, but the university has not provided one.", "I need an official fee breakdown for {term} to complete a financial verification process."),
    S("original_documents", "The administration office has not confirmed when I can collect my original admission documents.", "My original certificates are still held by the university even though the document-release request is complete."),
    S("document_acknowledgement", "The {office} has not issued an acknowledgement for the documents I submitted {period} ago.", "I handed in the required paperwork, but the official record does not show that the university received it."),
    S("admission_letter", "My admission confirmation letter has not been issued after the seat acceptance was completed.", "I need the official admission letter for {purpose}, but the admissions office has not sent it."),
    S("admission_category", "The admission category recorded in my university file does not match the verified application documents.", "The student record shows an incorrect admission quota, and I need the admissions office to correct it."),
    S("enrollment_number", "The enrollment number printed on my official university document is different from the number in my admission record.", "My student identity document contains an incorrect enrollment number and needs administrative reissue."),
    S("hostel_fee_receipt", "The accounts office has not issued the official receipt for my hostel fee payment.", "I need a stamped hostel-fee receipt for my records, but the administration counter has not provided it."),
    S("bank_details", "The bank account details I submitted for the scholarship record have not been updated by the university.", "The accounts section still has my previous bank information despite receiving the corrected details."),
    S("parent_details", "The emergency contact number in my official student file is outdated after I submitted the correction form.", "The administration record still lists the old parent contact details for my student account."),
    S("category_certificate", "The verification status of my category certificate has not changed after I submitted the original document.", "The admissions office has not confirmed whether my category proof has been accepted for the student record."),
    S("document_stamp", "The official copy of my {document} is missing the required university seal and authorised signature.", "I received the requested document, but it has not been attested by the registrar as required for {purpose}."),
    S("student_status_letter", "My student-status letter contains the wrong admission date and needs an official correction.", "The university letter confirming my current enrollment has incorrect details in the administrative record."),
    S("id_name_correction", "The name printed on my student identity card is incorrect even though the admission form has the right spelling.", "I need the administration office to reissue my ID after correcting the official name entry."),
    S("marksheet_copy", "I need an officially attested duplicate copy of my semester marksheet for {purpose}.", "The examination office has not provided the certified copy of the result document I requested."),
    S("final_certificate", "My final completion certificate is still pending even though all programme requirements are cleared.", "The university record shows that I completed the degree, but the official completion document has not been issued."),
    S("exam_fee_receipt", "The receipt issued for {amount} contains the wrong amount and needs correction by the accounts office.", "My official examination-fee receipt does not match the amount shown on the submitted payment proof."),
    S("admission_refund", "My admission cancellation has been approved, but the related refund has not been processed.", "The accounts office has not confirmed the refund calculation after my admission withdrawal."),
    S("student_file", "The administration counter cannot locate the documents already submitted in my student file.", "The {office} has asked me to resubmit paperwork that was handed in during the previous verification round."),
    S("official_receipt", "I need an official receipt for {amount}, but the university portal record has not been matched by the accounts desk.", "The accounts section has not provided a stamped payment acknowledgement for the amount paid to the university."),
]

SCENARIOS = {
    "academics": ACADEMIC_CLAIMS,
    "hostel": HOSTEL_CLAIMS,
    "technical_support": TECH_CLAIMS,
    "administration": ADMIN_CLAIMS,
}
SLOTS = {
    "academics": COMMON_SLOTS,
    "hostel": HOSTEL_SLOTS,
    "technical_support": TECH_SLOTS,
    "administration": ADMIN_SLOTS,
}

OPENINGS = [
    "", "Please help me with this issue. ", "I am raising a ticket about this. ",
    "Could someone review the following? ", "I need assistance with this request. ",
    "I wanted to report the following problem. ",
    "This has become difficult to manage. ",
    "I would appreciate help with this matter. ",
]

DETAILS = {
    "academics": [
        "This is affecting my planning for the next assessment.",
        "The issue has continued since the start of this teaching week.",
        "Other students in my section have noticed the same academic discrepancy.",
        "I have already asked during class but still need an official clarification.",
        "The next academic deadline is approaching.",
        "I need the correct information before finalising my study plan.",
        "This has left our group unsure how to complete the required coursework.",
        "I would prefer to resolve the record before the semester closes.",
    ],
    "hostel": [
        "The problem is affecting other residents on this floor as well.",
        "It has continued for several days despite an earlier verbal report.",
        "The disruption is making it difficult to follow the normal hostel routine.",
        "Residents have had to use the facility in the next block.",
        "The issue is most noticeable during the morning and evening rush.",
        "We have informed the hostel desk, but the situation has not changed.",
        "It is becoming difficult for residents to use the shared space safely.",
        "A maintenance update would help everyone plan around the disruption.",
    ],
    "technical_support": [
        "I have tried signing out and signing back in, but the issue remains.",
        "The same error appears after restarting the device.",
        "It is preventing me from completing a university task.",
        "The problem occurs on more than one browser.",
        "I first noticed it after the latest service update.",
        "I have checked my connection and the fault is still present.",
        "Other students using the same service have reported a similar problem.",
        "I can provide a screenshot of the error if that helps the investigation.",
    ],
    "administration": [
        "The submission deadline is approaching and I need a clear status.",
        "I have already handed in the supporting documents at the counter.",
        "I need the updated record for an official university process.",
        "The office acknowledgement has not arrived yet.",
        "This is holding up another required university submission.",
        "I can provide the original proof again if the office needs it.",
        "I would appreciate a written update for my records.",
        "The matter has remained pending longer than the stated processing period.",
    ],
}

REQUESTS = {
    "academics": [
        "Could the academic coordinator review the case and confirm the next step?",
        "Please clarify the academic process and let me know whether any supporting document is required.",
        "Could this be reviewed before the next assessment window closes?",
        "Please update the course record if the submitted information is correct.",
        "Let me know which faculty member or academic office should handle this request.",
        "An update would help me plan the remaining coursework.",
        "Could the department confirm the applicable rule and the expected resolution date?",
        "Please share the correct procedure so I can complete the academic requirement.",
    ],
    "hostel": [
        "Could maintenance inspect the area and confirm when it will be attended to?",
        "Please inform the warden so residents can plan around the disruption.",
        "Kindly arrange a repair visit and share an estimated time.",
        "Could the hostel office record this request and update me on the action?",
        "Please check whether a temporary arrangement is available.",
        "An update would help us manage the issue safely.",
        "Could someone from the hostel team inspect it during the next maintenance round?",
        "Please let the residents know when the facility will be usable again.",
    ],
    "technical_support": [
        "Could IT support investigate the fault and advise how I should proceed?",
        "Please check the system logs and confirm whether this is a known service issue.",
        "Kindly investigate and let me know when the service is expected to work.",
        "Could you share a supported workaround while the issue is being fixed?",
        "Please check the configuration rather than closing the ticket as resolved.",
        "An update would help me continue using the university service.",
        "Could the technical team reproduce the error and confirm the fix?",
        "Please let me know whether any additional device or account details are needed.",
    ],
    "administration": [
        "Could the responsible office verify the record and confirm the expected processing time?",
        "Please share the acknowledgement number and the next approval step.",
        "Kindly check the submitted paperwork and let me know if anything is still missing.",
        "Could the accounts or registrar team review the entry and reply in writing?",
        "Please advise whether I need to submit a correction form in person.",
        "An update would help me complete the university paperwork on time.",
        "Could the office confirm when the corrected document will be ready for collection?",
        "Please provide a written status so I can plan the remaining formalities.",
    ],
}

AMBIGUOUS_CASES = [
    ("My semester registration is blocked and the fee status on the student record looks wrong.", "Academics or administration", "Could be course-registration approval or fee-record reconciliation."),
    ("I cannot enter the hostel because my card is not working and the room allocation is also unclear.", "Hostel or technical support", "Could be accommodation/warden handling or an access-card device fault."),
    ("The online examination page will not open and I am not sure whether my exam registration is complete.", "Academics or technical support", "Combines examination eligibility with a portal malfunction."),
    ("My scholarship form is stuck on the website and the verification office says it has not received it.", "Administration or technical support", "Could be a document-processing delay or an upload/service failure."),
    ("I need to change my hostel room because the Wi-Fi and the room condition are both poor.", "Hostel or technical support", "Combines a maintenance/accommodation request with network connectivity."),
    ("The fee payment went through, but the portal still shows an error and my receipt is missing.", "Administration or technical support", "Could be a payment reconciliation problem or a payment portal failure."),
    ("My attendance is not updated after the classroom scanner failed during the lecture.", "Academics or technical support", "Could be a faculty attendance correction or a malfunctioning scanner."),
    ("The lab computer is broken and I have missed the practical assessment because of it.", "Academics or technical support", "Combines a hardware incident with an academic assessment consequence."),
    ("The hostel mess card has the wrong balance and the reader sometimes rejects it.", "Administration or technical support", "Could be stored-value account reconciliation or reader hardware failure."),
    ("My student ID has incorrect details and the gate reader will not accept it.", "Administration or technical support", "Could be a record correction or a faulty access-control device."),
    ("I was moved to a different class section, but the timetable and the ERP both show different information.", "Academics or technical support", "Could be an academic allocation issue or inconsistent portal data."),
    ("The hostel office says my late-entry request is approved, but the online permission system shows pending.", "Hostel or technical support", "Could be warden approval handling or a system synchronisation problem."),
    ("My certificate application is delayed because the portal does not show the documents I uploaded.", "Administration or technical support", "Could be administrative verification or an upload malfunction."),
    ("I cannot attend the scheduled class because the classroom projector and microphone are not working.", "Academics or technical support", "Could be a class-delivery concern or classroom AV equipment fault."),
    ("The hostel room is unavailable in the allocation list and the residence portal keeps timing out.", "Hostel or technical support", "Could be a room-allocation decision or a portal outage."),
    ("My revaluation request is pending, and the result page has stopped loading whenever I check it.", "Academics or technical support", "Could be an academic review delay or a results-portal malfunction."),
    ("The accounts office says my payment is confirmed, but the ERP still blocks my course registration.", "Administration or academics", "Could require fee reconciliation or academic registration approval."),
    ("The hostel maintenance request is closed online, but the leaking pipe has not been repaired.", "Hostel or technical support", "Could be a physical maintenance issue or an inaccurate ticketing-system status."),
    ("My ID card replacement is approved, but the card printer at the office is showing an error.", "Administration or technical support", "Could be an administrative issuance delay or a printer fault."),
    ("The attendance percentage is wrong and the biometric device did not recognise me in several classes.", "Academics or technical support", "Could be a faculty record correction or a repeated biometric device fault."),
    ("The mess refund has not arrived, and the payment app shows two different balances.", "Administration or technical support", "Could be a refund/accounting issue or a payment application defect."),
    ("The hostel room change was approved verbally, but the online allotment still lists my old room.", "Hostel or administration", "Could be a residence allocation action or an official record update delay."),
    ("My scholarship amount is incorrect and the student portal will not let me download the statement.", "Administration or technical support", "Could be a scholarship accounting discrepancy or a portal download fault."),
    ("The examination timetable has changed in the portal, but the department notice board shows the old date.", "Academics or technical support", "Could be an academic scheduling decision or inconsistent publication across systems."),
    ("The fee receipt has the wrong student number, and the office counter cannot open my payment record.", "Administration or technical support", "Could be a record correction or an internal system access issue."),
]


IRRELEVANT_CASES = [
    "Who won yesterday's international cricket match?",
    "Suggest a good thriller movie to watch this weekend.",
    "What is the weather forecast for Jaipur tomorrow?",
    "How do I cook vegetable biryani at home?",
    "Which phone has the best camera under twenty thousand rupees?",
    "Can you explain the rules of chess?",
    "I want a travel itinerary for three days in Goa.",
    "Recommend some songs for a birthday party playlist.",
    "How can I start growing tomatoes on my balcony?",
    "What is the latest football league table?",
    "Please compare two personal laptops for gaming.",
    "How do I make cold coffee without a blender?",
    "Tell me a joke about programmers.",
    "What are some good exercises for a beginner runner?",
    "Can you suggest a gift for my cousin's wedding?",
    "How do I remove a stain from a cotton shirt?",
    "What is the capital city of Australia?",
    "Explain how rainbows are formed.",
    "Which book should I read after finishing a mystery novel?",
    "Plan a weekend trip to Udaipur with a small budget.",
    "How do I take better photographs at night?",
    "What is the exchange rate between dollars and euros?",
    "Can you recommend a simple pasta recipe?",
    "How do I train a puppy to sit?",
    "What are the best settings for a racing game?",
    "I need help choosing curtains for my living room.",
    "Tell me the history of the Taj Mahal.",
    "What time does the sun set in Mumbai today?",
    "How do I fix a bicycle chain that keeps slipping?",
    "Suggest a caption for my mountain holiday photo.",
    "Can you explain the difference between tea and herbal infusion?",
    "Which series has a strong mystery storyline?",
    "How do I make a paper airplane that flies far?",
    "What is the best way to organise a kitchen pantry?",
    "Recommend a few beginner-friendly board games.",
    "How can I improve my handwriting?",
    "What should I pack for a winter vacation?",
    "Can you write a short poem about the ocean?",
    "Which camera lens is useful for wildlife photography?",
    "How do I prepare a budget for a family holiday?",
    "What are the health benefits of walking in a park?",
    "Explain the rules of badminton doubles.",
    "How do I make a basic chocolate cake?",
    "Suggest a playlist for a long road trip.",
    "What are some indoor plants that need little sunlight?",
    "How do I clean dust from a ceiling fan at home?",
    "Which tourist places are popular in Kerala?",
    "Tell me a fun fact about the solar system.",
    "Can you recommend a comfortable pair of running shoes?",
    "How do I build a simple bird feeder?",
    "What is the plot of the latest superhero film?",
    "Give me ideas for a themed birthday decoration.",
    "How do I make homemade paneer?",
    "Which musical instrument is easiest for beginners?",
    "How can I keep indoor plants alive during summer?",
    "What is the difference between a comet and an asteroid?",
    "Suggest a two-day sightseeing plan for Mysuru.",
    "How do I choose a suitable paint colour for a bedroom?",
    "What are the basic rules of volleyball?",
    "Can you suggest names for a pet cat?",
    "How do I make a simple paper lantern?",
    "Which animated films are suitable for family movie night?",
    "What is the best month to visit Ladakh?",
    "Explain why the moon changes shape during the month.",
    "How can I improve my public speaking for a wedding toast?",
    "Recommend a few easy breakfast ideas.",
    "What are some creative uses for old glass jars?",
    "How do I care for leather shoes?",
    "Which is better for a holiday, hills or beaches?",
    "Tell me about the origin of the Olympic Games.",
    "How do I make a travel photo collage?",
    "Can you suggest a simple home workout without equipment?",
    "What is the meaning of the word serendipity?",
    "How do I prepare for a local photography competition?",
    "Recommend a few podcasts about history.",
    "What is the difference between espresso and cappuccino?",
    "How can I make my garden attract butterflies?",
    "Suggest a name for a weekend football team.",
    "What are some ways to reduce food waste at home?",
    "Can you explain how a hot-air balloon works?",
    "Which places are worth visiting in Varanasi for tourists?",
    "How do I create a monthly grocery list?",
    "Recommend a few classic comedy films.",
    "What should I wear to an outdoor summer wedding?",
    "How do I make a simple origami crane?",
    "What are the main constellations visible in winter?",
    "Can you suggest a beginner recipe using chickpeas?",
    "How do I plan a surprise anniversary dinner at home?",
    "Which sport is best for improving hand-eye coordination?",
    "Tell me about the architecture of Jaipur's old city.",
    "How can I learn to play a song on the guitar?",
    "What are some quiet destinations for a short holiday?",
    "How do I remove background noise from a personal video?",
    "Suggest a few names for a small coffee shop.",
    "What is the difference between a lake and a lagoon?",
    "Can you recommend a documentary about marine life?",
    "How do I organise a family game night?",
    "What are some simple ways to decorate a balcony?",
    "Explain how a solar eclipse happens.",
    "Which desserts can be made without an oven?",
    "How do I choose a good backpack for a day hike?",
]
IRRELEVANT_CASES = IRRELEVANT_CASES[:100]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def choose_slots(rng: random.Random, slots: dict[str, list[str]]) -> dict[str, str]:
    return {key: rng.choice(values) for key, values in slots.items()}


def render_claim(rng: random.Random, scenario: dict[str, Any], slots: dict[str, list[str]]) -> str:
    template = rng.choice(scenario["claims"])
    return template.format(**choose_slots(rng, slots))


def candidate_text(rng: random.Random, category: str, scenario: dict[str, Any]) -> str:
    claim = render_claim(rng, scenario, SLOTS[category])
    opening = rng.choice(OPENINGS)
    parts = [opening + claim]
    # Keep most messages short, while still providing some medium-length
    # examples that resemble detailed helpdesk tickets.
    style = rng.choices(
        ["claim_only", "detail", "request", "both"],
        weights=[22, 28, 32, 18], k=1
    )[0]
    if style in {"detail", "both"}:
        parts.append(rng.choice(DETAILS[category]))
    if style in {"request", "both"}:
        parts.append(rng.choice(REQUESTS[category]))
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def make_candidate_pool(original: pd.DataFrame, rng: random.Random) -> list[dict[str, str]]:
    pool: list[dict[str, str]] = []
    for category in CATEGORIES:
        seen_for_category: set[str] = set()
        scenarios = SCENARIOS[category]
        # 60 variants per scenario yields a large deterministic candidate pool.
        # We accept a diverse 25-per-scenario-equivalent total after duplicate
        # filtering, while preserving scenario IDs for grouped evaluation.
        for index, scenario in enumerate(scenarios, start=1):
            scenario_id = f"{category}__scenario_{index:02d}_{scenario['name']}"
            accepted = 0
            attempts = 0
            while accepted < 60 and attempts < 500:
                attempts += 1
                text = candidate_text(rng, category, scenario)
                key = normalize_text(text)
                if len(key.split()) < 6 or key in seen_for_category:
                    continue
                seen_for_category.add(key)
                pool.append({
                    "text": text,
                    "category": category,
                    "source": SOURCE_NAME,
                    "group_id": scenario_id,
                })
                accepted += 1
    return pool


def greedy_near_duplicate_filter(
    original_texts: list[str],
    candidates: list[dict[str, str]],
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Reject exact and very-close candidates using character n-gram cosine.

    A nearest-neighbour query over the sparse TF-IDF matrix is used instead of
    repeatedly multiplying against a growing matrix; this keeps generation
    practical on standard student laptops. Candidate rows whose nearest
    non-self neighbour is above the high similarity threshold are flagged.
    """
    original_keys = {normalize_text(t) for t in original_texts}
    unique_candidates: list[dict[str, str]] = []
    seen = set(original_keys)
    rejected_exact = 0
    for row in candidates:
        key = normalize_text(row["text"])
        if key in seen:
            rejected_exact += 1
            continue
        seen.add(key)
        unique_candidates.append(row)

    all_texts = original_texts + [row["text"] for row in unique_candidates]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=1,
        max_features=160_000, sublinear_tf=True, dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(all_texts)
    candidate_matrix = matrix[len(original_texts):]

    neighbours = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute", n_jobs=1)
    neighbours.fit(matrix)
    distances, indices = neighbours.kneighbors(candidate_matrix, return_distance=True)
    # The nearest neighbour is the row itself (distance zero); use the next.
    nearest_similarity = 1.0 - distances[:, 1]

    accepted_rows: list[dict[str, str]] = []
    rejected_near = 0
    # Retain candidates with no very-close match. The query compares each row
    # with the complete original-plus-candidate pool; the group_id sidecar then
    # keeps related scenario variants together during train/test splitting.
    for row, similarity in zip(unique_candidates, nearest_similarity):
        if float(similarity) >= threshold:
            rejected_near += 1
            continue
        accepted_rows.append(row)

    return accepted_rows, {
        "rejected_exact_duplicates": rejected_exact,
        "rejected_near_duplicates_at_threshold": rejected_near,
        "accepted_before_category_trimming": len(accepted_rows),
    }


def build_ambiguous_cases() -> pd.DataFrame:
    lead_ins = [
        "I am not sure which department should handle this: ",
        "Could you help route this request? ",
        "I have received conflicting guidance about this: ",
        "The issue seems to involve more than one office: ",
        "I need a person to review this situation: ",
    ]
    endings = [
        " I cannot tell whether the main problem is procedural or technical.",
        " The issue is still unresolved and I need the correct team to assess it.",
        " I have tried the usual steps, but the responsibility is unclear.",
        " Please review the full situation before assigning a department.",
        " The request may need input from both teams.",
    ]
    rows = []
    for base_index, (base, expected, reason) in enumerate(AMBIGUOUS_CASES):
        for variant in range(4):
            lead = lead_ins[(base_index + variant) % len(lead_ins)]
            ending = endings[(base_index * 2 + variant) % len(endings)]
            rows.append({
                "text": lead + base + ending,
                "expected_status": "manual_review",
                "possible_categories": expected,
                "reason": reason,
            })
    return pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)


def build_irrelevant_cases() -> pd.DataFrame:
    rows = []
    for text in IRRELEVANT_CASES:
        rows.append({"text": text, "expected_status": "manual_review", "reason": "Out of scope: not a university student-support request."})
    return pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)


def nearest_similarity_summary(texts: list[str]) -> dict[str, Any]:
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=250_000, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    # For this dataset size, a sparse full similarity matrix is tractable.
    similarity = (matrix @ matrix.T).tocsr()
    similarity.setdiag(0)
    nearest = []
    for row_idx in range(similarity.shape[0]):
        start, end = similarity.indptr[row_idx], similarity.indptr[row_idx + 1]
        vals = similarity.data[start:end]
        nearest.append(float(vals.max()) if len(vals) else 0.0)
    return {
        "char_tfidf_nearest_neighbor_max": max(nearest) if nearest else 0.0,
        "char_tfidf_nearest_neighbor_median": float(pd.Series(nearest).median()) if nearest else 0.0,
        "rows_with_nearest_similarity_ge_0_90": int(sum(x >= 0.90 for x in nearest)),
        "rows_with_nearest_similarity_ge_0_95": int(sum(x >= 0.95 for x in nearest)),
        "method": "TF-IDF cosine similarity over character 3-5 grams (char_wb)",
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ORIGINAL_PATH.exists():
        if not MAIN_PATH.exists():
            raise FileNotFoundError(f"Neither {ORIGINAL_PATH} nor {MAIN_PATH} exists.")
        # Snapshot the initial dataset only once so re-running never replaces it
        # with already-expanded rows.
        initial = pd.read_csv(MAIN_PATH, keep_default_na=False)
        if not {"text", "category", "source"}.issubset(initial.columns):
            raise ValueError("Initial dataset must include text, category, and source columns.")
        initial.to_csv(ORIGINAL_PATH, index=False, encoding="utf-8")

    original = pd.read_csv(ORIGINAL_PATH, keep_default_na=False)
    required = ["text", "category", "source"]
    if not set(required).issubset(original.columns):
        raise ValueError(f"Original dataset must include columns: {required}")
    original = original[required].copy()
    original["text"] = original["text"].astype(str).str.strip()
    original["category"] = original["category"].astype(str).str.strip().str.lower()
    original["source"] = original["source"].astype(str).str.strip()
    if set(original["category"].unique()) != set(CATEGORIES):
        raise ValueError("Original dataset must contain exactly the four required categories.")
    original_counts = original["category"].value_counts().to_dict()

    rng = random.Random(RANDOM_SEED)
    candidates = make_candidate_pool(original, rng)
    original_texts = original["text"].tolist()
    filtered, duplicate_stats = greedy_near_duplicate_filter(original_texts, candidates)

    # Deterministically shuffle within category before selecting the exact target.
    selected: list[dict[str, str]] = []
    for category in CATEGORIES:
        rows = [row for row in filtered if row["category"] == category]
        rng.shuffle(rows)
        if len(rows) < NEW_PER_CATEGORY:
            raise RuntimeError(
                f"Only {len(rows)} unique candidates survived for {category}; "
                f"need {NEW_PER_CATEGORY}. Increase candidate generation or review the similarity threshold."
            )
        selected.extend(rows[:NEW_PER_CATEGORY])

    synthetic = pd.DataFrame(selected, columns=["text", "category", "source", "group_id"])
    main = pd.concat([original, synthetic[["text", "category", "source"]]], ignore_index=True)

    # Group sidecar: original rows are singleton groups; generated paraphrase
    # families share a scenario group so they cannot appear in both train/test.
    original_groups = []
    seen_original: dict[str, str] = {}
    for idx, row in original.reset_index(drop=True).iterrows():
        key = normalize_text(row["text"])
        group = seen_original.setdefault(key, f"original_group_{idx + 1:04d}")
        original_groups.append({"text": row["text"], "category": row["category"], "source": row["source"], "group_id": group})
    group_frame = pd.concat([pd.DataFrame(original_groups), synthetic], ignore_index=True)

    ambiguous = build_ambiguous_cases()
    irrelevant = build_irrelevant_cases()

    # Core integrity checks.
    normalized = main["text"].map(normalize_text)
    counts = main["category"].value_counts().to_dict()
    new_counts = synthetic["category"].value_counts().to_dict()
    assert len(synthetic) == 4_000, f"Expected 4,000 new rows, got {len(synthetic)}"
    assert all(new_counts.get(category, 0) == NEW_PER_CATEGORY for category in CATEGORIES)
    assert normalized.nunique() == len(main), "Exact/normalized duplicate text detected in final dataset."
    assert main["text"].str.strip().ne("").all()
    assert main["category"].isin(CATEGORIES).all()
    assert main.isna().sum().sum() == 0
    assert len(ambiguous) == 100 and len(irrelevant) == 100

    # Write final files.
    main.to_csv(MAIN_PATH, index=False, encoding="utf-8")
    group_frame.to_csv(GROUPS_PATH, index=False, encoding="utf-8")
    ambiguous.to_csv(AMBIGUOUS_PATH, index=False, encoding="utf-8")
    irrelevant.to_csv(IRRELEVANT_PATH, index=False, encoding="utf-8")

    # Audit the final training corpus. This is an automated similarity screen,
    # not a human semantic review.
    nn_summary = nearest_similarity_summary(main["text"].tolist())
    word_counts = main["text"].astype(str).str.split().str.len()
    category_stats = {}
    for category in CATEGORIES:
        subset = main.loc[main["category"] == category, "text"].astype(str)
        lengths = subset.str.split().str.len()
        category_stats[category] = {
            "original_examples": int(original_counts.get(category, 0)),
            "new_examples": int(new_counts.get(category, 0)),
            "final_examples": int(counts.get(category, 0)),
            "mean_words": round(float(lengths.mean()), 2),
            "median_words": float(lengths.median()),
            "unique_texts": int(subset.map(normalize_text).nunique()),
        }

    report = {
        "project": "Student Support Ticket Classifier",
        "generation_seed": RANDOM_SEED,
        "generation_method": "Deterministic, hand-authored scenario templates with domain-specific slot pools and phrasing/context variations.",
        "original_dataset": str(ORIGINAL_PATH.relative_to(ROOT)),
        "original_rows": int(len(original)),
        "new_rows": int(len(synthetic)),
        "new_examples_per_category_target": NEW_PER_CATEGORY,
        "final_rows": int(len(main)),
        "columns_preserved": ["text", "category", "source"],
        "category_distribution": category_stats,
        "source_distribution": {k: int(v) for k, v in main["source"].value_counts().items()},
        "quality_checks": {
            "normalized_exact_duplicates_in_final": int(len(main) - normalized.nunique()),
            "missing_values": int(main.isna().sum().sum()),
            "blank_text_rows": int(main["text"].str.strip().eq("").sum()),
            "invalid_category_rows": int((~main["category"].isin(CATEGORIES)).sum()),
            "new_synthetic_rows": int((main["source"] == SOURCE_NAME).sum()),
            "ambiguous_evaluation_rows": int(len(ambiguous)),
            "irrelevant_evaluation_rows": int(len(irrelevant)),
            "near_duplicate_filter": {
                "method": "character n-gram TF-IDF cosine against the original dataset and full generated candidate pool; candidates with a non-self neighbor at or above threshold are excluded",
                "threshold": NEAR_DUPLICATE_THRESHOLD,
                **duplicate_stats,
            },
            "final_nearest_neighbor_audit": nn_summary,
        },
        "label_quality_note": (
            "New rows are synthetic and assigned labels by their authored scenario and routing policy. "
            "Automated validation checks schema, category, duplicates, and text completeness; it is not a substitute for human label review."
        ),
        "split_leakage_note": (
            "ticket_groups.csv assigns one group ID to each synthetic scenario family. "
            "Use a stratified group split (not a plain random row split) so close variants from the same scenario family do not cross train/test."
        ),
        "global_word_count": {
            "mean": round(float(word_counts.mean()), 2),
            "median": float(word_counts.median()),
            "minimum": int(word_counts.min()),
            "maximum": int(word_counts.max()),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Dataset expansion completed.")
    print(f"Original rows: {len(original)}")
    print(f"New rows: {len(synthetic)}")
    print(f"Final rows: {len(main)}")
    print("New examples by category:", new_counts)
    print("Final examples by category:", counts)
    print(f"Ambiguous test cases: {len(ambiguous)}")
    print(f"Irrelevant test cases: {len(irrelevant)}")
    print(f"Exact/normalized duplicates in final dataset: {len(main) - normalized.nunique()}")
    print(f"Near-duplicate filter rejected: {duplicate_stats['rejected_near_duplicates_at_threshold']}")
    print(f"Quality report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
