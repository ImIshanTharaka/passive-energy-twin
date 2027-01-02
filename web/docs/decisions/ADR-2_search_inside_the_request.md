# ADR-2: The search runs inside the request, no job queue

**Status:** accepted, 31 December 2026; number of workers measured in step 5.2 (1 January 2027)

**Situation.** One search takes 2.3 s on the Mac and about 5.5 s on a 2-core cloud computer. It uses the processor fully, so it would block every other user if it ran inside the backend process.

**Decision.** The browser sends one request and waits for the answer. The backend hands the search to a small fixed number of worker processes, started once with the models already loaded. If all are busy, the request waits a limited time and then gets a clear "busy" message.

**Rejected**
- *A job queue* (for example Celery with Redis: send a job, ask again and again whether it is done). Right for work of minutes. Here it adds a second server, stored jobs and more code to save a wait of seconds.
- *Threads instead of processes.* Python runs one thread's calculations at a time, so users would slow each other down.
- *A new process per search.* Loading the libraries and models each time adds seconds.

**Consequences**
- (+) Simple to build and test; nothing is stored.
- (−) Each worker needs memory: about 0.45 GB more per worker (measured). Two fit in a server of 2 GB, with 0.6 GB to spare.
- (−) If the browser closes, the answer is lost, but asking again takes only seconds.
- Change this decision if a search ever takes longer than about 30 s.
