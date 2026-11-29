# Jamal Mohamed College (Autonomous), Tiruchirappalli — Knowledge Base (`data/`)

Intha folder-la irukura **ella subfolders-ayum** chatbot automatic-aa scan panni (`rglob`) index pannum!

## Complete Folder Structure

```text
data/
├── general/                     # About JMC, administration, vision/mission, NAAC/NIRF
├── admissions/                  # Prospectus, eligibility, fee structure, admission forms
├── scholarships/                # Govt (BC/MBC/SC/ST), Minority, Central & Endowment circulars
├── academics/
│   ├── calendar/                # Yearly Academic Calendar PDFs (auto-parsed into SQLite 365-day table!)
│   ├── regulations/             # CBCS regulations, attendance rules, subject codes
│   └── timetables/              # Class timetables & semester schedules
├── examinations/                # COE circulars, CIA & ESE schedules, arrear/revaluation notices
├── departments/                 # Department-wise syllabus PDFs, POs/PSOs, faculty lists
│   ├── arabic/
│   ├── computer_applications/   # BCA, MCA
│   ├── computer_science/        # B.Sc CS, IT, Data Science, Software Dev, M.Sc CS/IT
│   ├── commerce/                # B.Com, B.Com CA, B.Com IF, M.Com
│   ├── management_studies/      # BBA, MBA
│   ├── english/
│   ├── tamil/
│   ├── mathematics/
│   ├── physics/
│   ├── chemistry/
│   ├── botany_zoology/          # Botany, Zoology, Biotechnology, Microbiology
│   ├── nutrition_fashion/       # Nutrition & Dietetics, Fashion Tech & Costume Designing
│   └── humanities_social_work/  # Economics, History, MSW, Hotel Mgmt, Visual Comm
├── campus/
│   ├── hostel/                  # Men & Women hostel rules, mess timings, notices
│   ├── library/                 # General & Digital library guides, journals
│   └── transport/               # Bus routes & transport notices
├── placements/                  # Placement drives, recruiters, training schedules
├── circulars_notices/           # Daily college notices, holiday circulars, scanned images (PNG/JPG/PDF)
├── clubs_nss_ncc/               # NSS, NCC, Sports, Deeniyath & Moral Education, Associations
├── faqs/                        # Common student FAQs
├── structured/                  # Exact-lookup CSV tables -> SQLite DB
├── web_synced/                  # Auto-downloaded HTML & PDFs from www.jmc.edu
└── uploads/                     # Quick-drop uploads folder
```

## How to Add Files & Update Chatbot
1. Direct-aa Windows Explorer-la entha folder-la venalum `.pdf`, `.docx`, `.md`, `.txt`, `.csv`, `.png`, `.jpg` podalam — illa Streamlit app-la **Admin & Knowledge Base** tab-la folder select panni upload pannalam!
2. App sidebar-la **"🔄 Rebuild Knowledge Base"** click pannunga (or run `.\.venv\Scripts\python.exe ingest.py --local-vectors`).
