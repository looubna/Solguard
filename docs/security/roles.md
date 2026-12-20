# Logins and roles (10 November 2026)

**Why:** before this, anyone who could open the dashboard could see every worker's heart rate and core temperature,
and the engine sent the whole register (resting heart rate, personal limits, the medicine flag) to anyone who asked.
Now every person signs in, and **the engine checks the person's role on every request**. The screens also hide what a
role can't use, but the protection is in the engine.

## Two roles (changed 10 November 2026, same day: from four to two, at the user's request)

The law in the six countries asks for different staff depending on the number of workers:
- **Safety officer:** Qatar QCS 2014, 1 per 50 workers; UAE Resolution 44/2022, 100+ workers in construction; Bahrain
  Order 8/2013, 100+; Saudi Arabia, by headcount; Abu Dhabi, a registered OSH practitioner.
- **Nurse or paramedic:** Qatar, a nurse at 100+ workers and a clinic with a doctor at 500+; Saudi Decision 1/400, a
  paramedic at 50+.
- **First aiders:** Abu Dhabi, 1 per 50 workers; Bahrain, 1 per 20.

**A local lawyer should confirm each threshold before launch.** Whatever the site, everyone fits one of two roles:

| Role | Who | Sees | Can change |
|---|---|---|---|
| **Supervisor** | Foreman, crew lead, site manager, safety officer | Each worker's instruction and colour, position, alert log, cameras, site heat map, counts and statistics, the register's non-medical fields. **Never individual health values or medical fields** | Press **Done**, report symptoms; heat rules, cool places, first aider, cameras, stations, new analyses, wristband data; register workers; **add and change supervisor accounts** |
| **Medical staff** | Licensed nurse, paramedic or occupational doctor, on site or remote (the company's occupational health provider) | Everything a supervisor sees, plus each worker's health view and the register's medical fields | Only the medical fields: resting heart rate, personal alert limits, "heart rate not reliable (medicine)"; **add and change medical accounts**. **Signs in with a 6-digit code** |

- **Each role adds only its own kind, and only on its own sites.** Supervisors add supervisors; medical staff add
  medical staff. A supervisor can never give themselves (or anyone) access to health data, and nobody can change their
  own access.
- **First aiders** have no login: they hold a first-aid certificate, not a health licence. Their name and phone appear
  in the emergency instruction (Heat rules → First aider).
- **A person can hold a different role on each site** (`*` = every site).
- **A site with no medical staff:** nobody sees individual health values, and the medical fields can't be set. The
  alerts still work, because they come from the engine.
- **Accounts from the four-role version** convert automatically: admin and site safety lead become supervisor.

## How it works

- **Sign-in:** email and password.
  - Passwords are stored only as scrypt hashes.
  - A new person gets a temporary password from the Admin and must choose their own at the first sign-in (at least
    10 characters).
  - Medical staff also enter a **6-digit code** from an authenticator app (TOTP, the standard used by Microsoft and
    Google Authenticator). The Admin gives them the key once, in person.
- **Sessions:** a secure cookie (scripts can't read it; other websites can't use it).
  - Medical staff are signed out after 30 min idle, others after 12 h.
  - 5 wrong passwords lock the account for 15 min.
  - A role change or disabling ends the person's sessions.
- **The engine's check:** every one of the 92 routes has one written rule (`ROUTES` in `engine/heatsim/auth.py`). A
  route without a rule is refused, and a test fails. Devices (wristbands, weather stations, public station links) keep
  their own keys.
- **Health data:**
  - The health view (`workers?detail=true`) is for medical staff only, and every opening is logged.
  - The register's medical fields are removed from every answer for anyone who isn't medical.
  - A safety lead editing a worker can't change or erase the medical fields: the stored values are kept.
  - A CSV import by a safety lead ignores the medical columns.
- **Audit logs** (owner-only files):
  - sign-ins, failed attempts and account changes in `engine/data/auth/audit.jsonl` (Users → Sign-in log);
  - each site's own `audit.jsonl`: who changed the register and the heat rules (everyone on the site can read it), and
    who opened health views or changed which medical field (the field name, never the value; only medical staff see
    those lines).
- **Who pressed Done** is now recorded with each action.

## First sign-in

The first account is `admin@solguard.local`, now a **Supervisor on every site**. Its temporary password is in
`engine/data/auth/LOCAL_ACCOUNTS.json` (owner-only file).
1. Sign in with it and choose your own password.
2. Open **Users** to add supervisors.
3. Delete `LOCAL_ACCOUNTS.json` afterwards.

The first medical account is created once with:

`.venv/bin/python -m heatsim.auth create-user <email> "<name>" medical`

It prints the temporary password and the authenticator key, to hand to the nurse or doctor in person. From then on,
medical staff add their medical colleagues in **Users**.

## Medical staff: request access, licence check, national digital identity (10 November 2026, test version)

**Why:** someone who sees workers' health data must be a real person *and* hold a valid health licence. Neither a
supervisor nor the person themselves can decide that alone.

**How it works:**
1. **Request (open page):** "Medical staff: request access" on the sign-in page. The person enters their name, work
   email, the health authority that issued their licence (DHA, DOH, MOHAP, Qatar DHP, SCFHS, NHRA, Kuwait MOH, Oman
   MOH), the licence number and its expiry.
   - A plain privacy notice says what is kept and what isn't, and they must tick that they read it.
   - Optionally they first prove their identity with **UAE PASS**: the name comes from UAE PASS and the request is
     marked "Emirates ID verified" or "verified in person by biometrics".
   - The request **sees nothing**.
2. **Licence check (step 2):** the request appears only to **medical staff** (never supervisors), under Users →
   Access requests.
   - **Approve** stays disabled until the reviewer ticks "I checked this licence on the [authority] register: valid,
     and the name matches" and chooses one of *their own* medical sites.
   - Without UAE PASS, the page reminds them to check a photo ID in person.
   - A company's first medical person is approved by SOLGUARD: `.venv/bin/python -m heatsim.auth requests`, then
     `approve-request <id> <site>`.
3. **After approval:**
   - The account records the licence (authority, number, expiry) and **who checked it and when**.
   - UAE PASS users then sign in with UAE PASS: no password or code to hand over.
   - Others get a temporary password and an authenticator key, shown once, to hand over in person.
4. **Refused:** the request is deleted at once. The audit log keeps only "request refused" and the email, not the
   licence number.

**Privacy (data minimisation):**
- **From UAE PASS we keep only:** its user number (to recognise the person next time), the verification level and the
  name.
- **Not kept:** the Emirates ID number, mobile number, nationality and gender UAE PASS sends. No photos, no face data;
  any face check is done by the government (UAE PASS level SOP3) or by the person's own phone.
- **Basic UAE PASS accounts** (SOP1, Emirates ID not verified) are refused for medical access.
- **The request page** never receives the UAE PASS id or Emirates ID: only the verified name, email and level.

**National digital identities: one connector, one setting per country** (`engine/heatsim/national_id.py`):

| Country | System | Status | To switch it on |
|---|---|---|---|
| UAE | UAE PASS | **On, test environment** (public proof-of-concept credentials) | Production: UAE trade licence, Service Provider Agreement, recorded assessment; then `UAEPASS_ENV=production` and `UAEPASS_CLIENT_ID` / `_SECRET` |
| Bahrain | eKey 2.0 / eKey for Business (iGA) | Ready, off | Register with iGA; then the `NATIONALID_EKEY_*` settings |
| Saudi Arabia | Nafath (SDAIA National Information Center) | Ready, off | SDAIA agreement (or an approved provider); `NATIONALID_NAFATH_*` |
| Oman | THEQA (Oman National CERT) | Ready, off | Subscribe as a service provider; `NATIONALID_THEQA_*` |
| Qatar | Tawtheeq (National Authentication System) | Ready, off | When open to private companies (strategy 2024–2026); `NATIONALID_TAWTHEEQ_*` |
| Kuwait | Kuwait Mobile ID / Hawyti (PACI) | Listed | Uses PACI's own QR/push kit, not the standard protocol: an adapter after PACI's written approval |

- **The settings per country:** client id and secret from that authority, and either its OpenID configuration address or
  its three endpoint addresses. Optionally, which verification levels count for medical access.
- **A country's button appears only when it is switched on.** The others are listed as "Coming".
- **The same privacy rule for every country:** we keep the system's user number, the verification level, the name and
  the email. The national ID number, mobile number, nationality, gender, photos and face data are never kept, whatever
  the system sends.

**Checked (10 Nov 2026):**
- **Engine:** 157 tests pass, including:
  - a request sees nothing and a supervisor can't see requests;
  - approval needs the licence-check box and the reviewer's own site;
  - a refused request is deleted and the licence number isn't logged;
  - UAE PASS (simulated): the Emirates ID number, mobile and gender are not stored, and the approved nurse signs in
    with UAE PASS;
  - basic UAE PASS accounts are refused;
  - a second country (Nafath in the test) switches on by settings alone, keeps no national ID number, and Kuwait's
    kit-based system can't be switched on by settings.
- **Chrome:**
  - "Sign in with UAE PASS" reached the real UAE PASS test sign-in page ("UAE PASS Staging Sandbox"), which accepted
    the local return address (again after the change to the general connector);
  - the sign-in page lists the other countries as "Coming";
  - a demo request was sent with the privacy notice shown;
  - a test medical reviewer saw it with Approve disabled until the licence box and site were set, then approved it;
    the temporary password and key were shown once;
  - the stored account held only name, email, site, licence and who checked it;
  - demo accounts deleted afterwards; no console errors.
- **Not tested:** a full UAE PASS sign-in. It needs a UAE PASS *staging* account made with the staging app on a phone.

## Checks

- **Engine:** 152 tests pass, including the access tests:
  - every one of the 92 routes has a rule;
  - nothing works without signing in (WebSockets included);
  - supervisor: runs the site, but no health view, medical fields kept when they edit a worker, no other site;
  - supervisors add supervisors only: they can't create a medical account, touch one, or make themselves medical;
  - medical: needs the code, changes only the medical fields, can't register workers, adds medical staff only;
    audited by field name, and supervisors don't see those audit lines;
  - four-role accounts convert;
  - temporary password must be changed; lockout after 5 wrong passwords; logout ends the session.
- **Chrome, 10 Nov 2026** (temporary test accounts on the July replay site, deleted afterwards):
  - four-role version: every role checked (medical with the code, Users page in Arabic);
  - two-role version:
    - the supervisor has every site control and no health view (the engine refused the health view and removed the
      medical fields);
    - their Users page offers only "Supervisor" on their own site, with the medical account read-only;
    - no console errors.

## Not done yet

- **Company sign-in** (Microsoft 365 / Google Workspace): can be added later; the roles stay the same.
- **Email:** temporary passwords and keys are handed over in person (no email service yet).
- **Before a real site:** HTTPS (the cookie is then marked secure) and a local lawyer's check of the role thresholds
  and of health-data rules in each country.
