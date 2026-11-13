import subprocess
for line in subprocess.check_output(["ps","-eo","pid,etime,args"],text=True).splitlines():
    if "harness_rsi_round3_credit.py" in line or "bash round3_credit_assignment/launch.sh" in line:print(line)
