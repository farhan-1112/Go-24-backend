# Go-24 Citizen Portal - Real Device Test Checklist

This checklist is designed for manual testing on mobile browsers (Android Chrome, iOS Safari) and desktop browsers.

---

## 1. Authentication & Session
- [ ] **Citizen Login**: Log in with verified citizen account (`http://localhost:5173/login`). Verify redirect to `/citizen/dashboard`.
- [ ] **Backwards Compatibility**: Navigate to legacy `/dashboard` and verify automatic redirect to `/citizen/dashboard`.
- [ ] **Logout**: Log out and ensure back navigation prevents accessing `/citizen/dashboard` (redirects to `/login`).

---

## 2. Complaint Filing Form (`/citizen/complaints/new`)
- [ ] **Step 1 - Category Selection**:
  - Tap "Pothole / Road Damage" or "Garbage / Solid Waste".
  - Verify selection highlights with blue/green border and checkmark.
  - Verify "Continue" button enables.
- [ ] **Step 2 - Map & Geofencing**:
  - **Place Search**: Search `"Udayagiri"` (or `"ಉದಯಗಿರಿ"` in Kannada) in the combobox and pick the suggestion. Verify map pans/zooms, pin moves, and locality/pincode auto-populate. Out-of-Mysuru searches (e.g. `"Bengaluru"`, `"Nanjangud"`) return no outside results.
  - **GPS Detection**: Tap "Use My Current Location". Allow browser permission; verify accuracy circle renders, GPS coordinates populate if inside Mysuru, or out-of-Mysuru readings leave the pin unmoved with a clear warning.
  - **Boundary Verification**: Tap outside the dashed Mysuru polygon outline (or test coordinates outside Mysuru). Verify warning banner appears: *"Go-24 currently serves Mysuru City Corporation (MCC) boundaries only"* and pin is not moved outside Mysuru.
- [ ] **Step 3 - Photo Capture & EXIF**:
  - **Mobile Native Camera**: On mobile phone/tablet, tap "Take Photo with Camera". Verify native camera app launches immediately (not an in-page canvas).
  - **Gallery Selection**: Tap "Choose from Gallery". Select an existing JPEG/PNG.
  - **Compression**: Verify progress indicator *"Optimizing photo size while preserving metadata..."* appears and final compressed file size is shown (< 1.5 MB).
  - **Retake / Clear**: Tap "Retake" or "X" to re-select another photo.
- [ ] **Step 4 - Review & Submit**:
  - Review summary cards (Category, Locality, Coordinates, Thumbnail).
  - Enter optional description.
  - Tap "Submit Grievance".
  - **Double-Submit Prevention**: Verify submit button shows spinner and disables immediately to prevent duplicate submissions.
- [ ] **Step 5 - Confirmation Screen**:
  - Verify tracking ID (e.g., `GO24-MYS-7CNZD7`) is displayed prominently.
  - Tap "Copy" button; verify *"Copied to clipboard!"* message appears.
  - Tap "Track Grievance Now"; verify navigation to `/citizen/complaints/:trackingId`.

---

## 3. Citizen Dashboard (`/citizen/dashboard`)
- [ ] **Grievance Cards**: Verify all lodged complaints appear with tracking ID, category, locality, and submitted date in IST.
- [ ] **Unread Update Indicator**: When an officer updates status or sends a message, verify the blue "NEW UPDATE" badge appears on the complaint card.
- [ ] **Status Filter**: Filter by "Submitted", "In Progress", "Resolved", "Reopened", "Closed". Verify list updates accordingly.
- [ ] **Live Polling**: Leave dashboard open for >30 seconds. Verify subtle background refresh without page jump. Verify polling pauses when browser tab is inactive.
- [ ] **Action Button**: Verify prominent "+ Report a Problem" navigates directly to `/citizen/complaints/new`.

---

## 4. Tracking Detail & Feedback / Reopen (`/citizen/complaints/:trackingId`)
- [ ] **Detail View**: Verify status timeline, original photo, locality, and official officer message thread.
- [ ] **Privacy Verification**: Verify developer tools Network tab confirms NO `key_private`, NO raw EXIF GPS, and NO `trust_score` are present in API responses.
- [ ] **Unread Touch**: Navigating to tracking detail marks grievance as viewed; returning to dashboard confirms "NEW UPDATE" badge is cleared.
- [ ] **When Resolved - Rate & Close**:
  - When status is `resolved`, verify green resolution banner with "Rate & Close" and "Not Fixed, Reopen" buttons.
  - Tap "Rate & Close"; submit 1–5 stars and comment. Verify status transitions to `closed` and rating is displayed.
- [ ] **When Resolved - Reopen**:
  - Tap "Not Fixed, Reopen". Enter reason < 10 characters; verify "Confirm Reopen" button remains disabled.
  - Enter valid explanation (> 10 characters). Submit; verify status changes to `reopened` and department is notified.
