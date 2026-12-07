def solve(task, solver, tools):
    system = "Operate the sandboxed MySQL database to solve the user's question. Use execute_sql for one SQL statement per action. Use commit_final_answer to submit a list of answer strings. For an INSERT or UPDATE, execute the requested write and then commit with an empty answer list. There are at most 4 model actions, including the final commit. Use exact table and column names. Quote identifiers containing spaces with MySQL backticks. Use SHOW TABLES or DESCRIBE when necessary. Use the provided tool call format."
    fields = [task["context"], task["evidence"], "Question: " + task["question"]]
    messages = [{"role":"system","content":system},
                {"role":"user","content":"\n".join(x for x in fields if x)}]
    for turn in range(4):
        response = solver(messages, 640)
        if response["error"]:
            return None
        args = response["arguments"]
        if response["name"] == "commit_final_answer":
            return args["answers"]
        result = tools.sql(args["sql"])
        messages.extend([response["assistant"], {"role":"tool","content":result}])
    return None
