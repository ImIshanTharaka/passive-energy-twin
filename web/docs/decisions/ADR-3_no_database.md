# ADR-3: No database and no logins

**Status:** accepted, 31 December 2026 (5-D4)

**Situation.** The tool needs products, prices, limits and models, which change only when the researcher changes them. Users need to keep their work, but the research question does not need accounts.

**Decision.** The server stores nothing about users. Fixed data are files in the container, versioned with git. The browser holds the inputs and sends everything needed with each question. To keep work, the user saves a project file and opens it again (extra F8).

**Rejected**
- *Database with accounts.* Needs passwords, backups, privacy rules and a server that is always on.
- *Saving in the browser only.* Can vanish when the browser is cleaned, and cannot be sent to a colleague.

**Consequences**
- (+) No personal data to protect. Any copy of the container can answer any question, so copies can start and stop freely.
- (+) Every price has a history in git.
- (−) A lost project file cannot be recovered.
- (−) An opened project file and the climate values of an uploaded site come from outside and must be checked like any other input.
- Ordinary server logs still exist. They hold technical details only, not the building data.
