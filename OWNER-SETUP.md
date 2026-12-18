# HKE owner dashboard

This branch keeps the original main.py intact. The integration patch targets the main.py Git blob 33d93798f383bffabf316dbb63787bc465efec49. Apply it once to a clean checkout before starting the service. If the source differs, review placement again.

    test "$(git hash-object main.py)" = 33d93798f383bffabf316dbb63787bc465efec49
    git apply --unidiff-zero --check owner-hooks.patch
    git apply --unidiff-zero owner-hooks.patch
    python -m compileall -q main.py owner_api.py owner_access.py capture_jobs.py owner_push.py

Install requirements.txt. Use one application worker for in-memory owner sessions. Set HKE_OWNER_PASSWORD through the host secret settings to a unique password of 16 to 512 characters. Keep it out of the repository. The username is owner and the password is independent of the existing admin account.

Use an isolated MongoDB database and test payment provider in staging. Open /owner/ over HTTPS. Check login, sign-out and the test push on each device. Test the app in the background before relying on alerts. Back up and restrict database access, including owner_push_identity, owner_devices, owner_events and owner_capture_jobs. The Web Push private key is generated on first registration and stored in MongoDB. Keep it private.

Only new itinerary submissions, verified signatures and captured bookings with matching order and payment details are recorded. A signature alone does not prove a captured payment. Inspect jobs in state review after retries. Check logs for missed writes or failed pushes. A WhatsApp link opening does not create an enquiry. The callback endpoint requires a connected website form and explicit consent. Sign out to unsubscribe the device. Sessions expire after eight hours or a restart.

For rollback, redeploy the preceding release. Retain private records according to the business retention policy.
