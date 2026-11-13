# CPU test entry point correction

The direct file launch failed during import of the repository package, before any fixture forward/backward. cpu.log and exit_code=1 are preserved. The corrected entry point uses Python -m from the repository root; it changes no arithmetic or tolerance. Only the three original fixed precision cases are evaluated, once each. No Qwen loading, GPU operation, optimizer creation or training is permitted by either entry point. Any numerical test failure stops; no search for a passing precision ordering is performed.
