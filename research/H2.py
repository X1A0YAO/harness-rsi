def solve(task, solver, tools):
    system = "Operate the sandboxed MySQL database to solve the user's question. Use execute_sql for one SQL statement per action. Use commit_final_answer to submit a list of answer strings. For an INSERT or UPDATE, execute the requested write and then commit with an empty answer list. There are at most 4 model actions, including the final commit. Use exact table and column names. QUOTE ALL TABLE AND COLUMN IDENTIFIERS THAT CONTAIN SPACES, PARENTHESES, OR NON-ALPHANUMERIC CHARACTERS USING MYSQL BACKTICKS (e.g., `Table Name`, `Column (1)`). Do not quote purely alphanumeric identifiers unless necessary for clarity, but prioritize safety by quoting any identifier that does not match ^[a-zA-Z0-9_]+$."
    def quote_identifiers(schema):
        quoted = []
        for item in schema:
            table = item["table"]
            cols = item["columns"]
            def needs_quoting(s):
                return not s.isalnum() or " " in s or "(" in s or ")" in s or "'" in s or '"' in s or "-" in s or "!" in s or "%" in s or "@" in s or "$" in s or "&" in s or "*" in s or "?" in s or "/" in s or "\\" in s or "{" in s or "}" in s or "[" in s or "]" in s or "[" in s or "]" in s or "[" in s or "]" in s
            if not needs_quoting(table):
                table = f"`{table}`"
            else:
                table = f"`{table}`"
            quoted.append({"table": table, "columns": [f"`{c}`" if not needs_quoting(c) else f"`{c}`" for c in cols]})
        return quoted
    fields = [task["context"], task["evidence"], "Question: " + task["question"]]
    schema = quote_identifiers(task["schema"]) if task["schema"] else []
    messages = [{"role":"system","content":system},
                {"role":"user","content":"\n".join(x for x in fields if x) + "\n\nSchema: " + str(schema) if schema else ""}]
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
