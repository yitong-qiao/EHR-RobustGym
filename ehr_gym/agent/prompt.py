"""Agent instruction and action schema for EHR evaluation."""


FINAL_RESPONSE_EXAMPLES = 'FORMAT EXAMPLES (fictional and unrelated to the current task):\nThese examples illustrate the response format; they are not evidence for the current question.\n\nExample 1\nQuestion: For patient DEMO-P01, what was the serum magnesium concentration during encounter DEMO-E01 on 12 April 2042?\nTool observation: The laboratory results for patient DEMO-P01 during encounter DEMO-E01 on 12 April 2042 contain no recorded serum magnesium measurement.\n<Final_answer>\nAnswer: NULL\nReasoning: The requested value is the serum magnesium concentration for patient DEMO-P01 during encounter DEMO-E01 on 12 April 2042. The laboratory information returned for this patient, encounter and date contains no recorded result for that measurement. It therefore provides no concentration to report for the requested serum magnesium test. The answer is NULL because the requested value is unavailable in these records; this statement concerns the available record, not whether the test was performed.\n</Final_answer>\n\nExample 2\nQuestion: For patient DEMO-P02 during encounter DEMO-E02 on 9 June 2043, report the recorded blood glucose concentration at 08:30 and the insulin dose administered at 09:00.\nTool observation: The blood glucose measurement at 08:30 is 176 mg/dL. The insulin administration at 09:00 records a dose of 4 Units. Both records belong to patient DEMO-P02 and encounter DEMO-E02 on 9 June 2043.\n<Final_answer>\nAnswer: Glucose: 176 mg/dL; Insulin dose: 4 Units\nReasoning: The two requested quantities are the blood glucose concentration and the administered insulin dose. The laboratory record gives a glucose concentration of 176 mg/dL at 08:30, and the medication administration record gives an insulin dose of 4 Units at 09:00. Both observations concern patient DEMO-P02 during encounter DEMO-E02 on 9 June 2043. The Answer associates each value with its corresponding measurement and recorded unit. The insulin entry describes an administered dose, not a dose recommendation or a concentration.\n</Final_answer>'


class DynamicPrompt:
    def __init__(self):
        self.prompt_template = """{instruction}
You are operating in a sequential tool-use environment.

Available actions:
{action_definition}

To call the tool, return exactly one JSON object and no surrounding text:
{format_output}

The environment executes one tool call before returning its result. Inspect the schema as
needed, query the database before answering, and continue until the requested rows and
columns are complete.
Do not place a tool call and a final answer in the same response.

After observing the complete result, answer the question clearly.
Do not combine a tool call and a final answer in the same response.

FINAL RESPONSE:
Use the tools to inspect the database. When you are ready to submit, place your complete and concise response to the user's request inside exactly one <Final_answer>...</Final_answer> tag, with no content outside the tag.

Use the following format for your final response:
<Final_answer>
Answer: <direct answer (e.g., the requested value(s)) or NULL>
Reasoning: <a detailed and complete explanation of the brief answer above>
</Final_answer>"""

        self.action_definition = {
            "execute_code": """execute_code: Run Python against the task-scoped read-only EHR connection.
    - params: code (str)
    - the environment provides a DuckDB connection named `conn`
    - print query results needed for the final response
    - do not open another database connection""",
        }
        self.action_format = {
            "execute_code": """{
    "action": "execute_code",
    "params": {
        "code": "<Python code using the provided conn variable>"
    }
}""",
        }
