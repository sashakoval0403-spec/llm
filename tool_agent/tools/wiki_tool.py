import wikipedia
import re

wikipedia.set_lang("en")


def clean_query(query: str) -> str:
    """Remove question prefixes but keep capitalization."""
    query = query.strip()

    patterns = [
        r"^who is ",
        r"^what is ",
        r"^where is ",
        r"^when did ",
        r"^tell me about ",
        r"^give me info on ",
        r"^information about ",
    ]

    for p in patterns:
        query = re.sub(p, "", query, flags=re.IGNORECASE)

    return query.strip(" ?")


def search_wikipedia(query: str) -> str:
    clean = clean_query(query)
    if len(clean) < 3:
        return "Query too short for Wikipedia search."

    try:
        titles = wikipedia.search(clean, results=5)

        if not titles:
            return f"No Wikipedia entry found for '{query}'."

        for title in titles:
            try:
                summary = wikipedia.summary(title, sentences=2, auto_suggest=False)
                return summary
            except wikipedia.DisambiguationError:
                continue
            except wikipedia.PageError:
                continue

        return f"No clear Wikipedia page found for '{query}'."

    except wikipedia.DisambiguationError as e:
        options = ", ".join(e.options[:5])
        return f"The term '{clean}' is ambiguous. Did you mean: {options}?"

    except wikipedia.PageError:
        return f"No Wikipedia page found for '{query}'."

    except Exception as ex:
        return f"Wikipedia lookup failed: {str(ex)}"
