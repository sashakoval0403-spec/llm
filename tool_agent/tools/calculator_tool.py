def calculator(expression: str):
    try:
        allowed_chars = "0123456789+-*/(). "
        if any(c not in allowed_chars for c in expression):
            return "Invalid characters in expression."
        result = eval(expression)
        return f"The result of {expression} is {result}."
    except Exception as e:
        return f"Error calculating expression: {e}"
