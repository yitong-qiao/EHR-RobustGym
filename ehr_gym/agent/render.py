from .prompt import FINAL_RESPONSE_EXAMPLES


def render_system_prompt(prompt, permitted_actions, obs):
    """Render the exact model-visible system prompt for the initial turn."""
    instruction = obs["info"]["instruction"]
    action_definitions = "\n".join(
        prompt.action_definition[action] for action in permitted_actions
    )
    action_formats = "\nor\n".join(
        prompt.action_format[action] for action in permitted_actions
    )
    system_prompt = prompt.prompt_template.format(
        instruction=instruction,
        action_definition=action_definitions,
        format_output=action_formats,
    )
    if obs["info"].get("answer_format", "text") == "structured_answer":
        from ehr_gym.env.structured_feedback import STRUCTURED_ANSWER_LINE, STRUCTURED_ANSWER_INSTRUCTION
        original = "Answer: <direct answer (e.g., the requested value(s)) or NULL>"
        if system_prompt.count(original) != 1:
            raise ValueError("The answer scaffold does not match the structured answer protocol")
        system_prompt = system_prompt.replace(original, STRUCTURED_ANSWER_LINE)
        system_prompt += "\n\n" + STRUCTURED_ANSWER_INSTRUCTION
    if obs["info"].get("answer_format", "text") == "text":
        system_prompt += "\n\n" + FINAL_RESPONSE_EXAMPLES
    suffix = obs["info"].get("system_prompt_suffix", "").strip()
    if suffix:
        system_prompt = f"{system_prompt}\n\n{suffix}"
    return system_prompt
