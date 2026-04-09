"""
CLI — run the support agent interactively in your terminal.
Usage: python main.py
"""
import uuid
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich import print as rprint

from agent.graph import run_agent
from agent.memory.store import AgentMemory
from observability.tracer import Tracer

console = Console()


def main():
    console.print(Panel.fit(
        "[bold cyan]Production Customer Support Agent[/]\n"
        "[dim]Local • Free • Powered by Ollama + LangGraph[/]",
        border_style="cyan"
    ))
    console.print("[dim]Type 'quit' to exit | 'stats' to see trace stats | 'clear' to reset session[/]\n")

    session_id = str(uuid.uuid4())
    memory = AgentMemory()
    tracer = Tracer()

    while True:
        try:
            user_input = console.input("[bold green]You:[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/]")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            console.print("[dim]Goodbye![/]")
            break

        if user_input.lower() == "stats":
            stats = tracer.get_stats()
            rprint(stats)
            continue

        if user_input.lower() == "clear":
            session_id = str(uuid.uuid4())
            memory = AgentMemory()
            console.print("[dim]Session cleared.[/]")
            continue

        with console.status("[bold yellow]Thinking...[/]", spinner="dots"):
            try:
                result = run_agent(
                    user_input=user_input,
                    session_id=session_id,
                    memory=memory,
                    tracer=tracer,
                )
            except Exception as e:
                console.print(f"[red]Error: {e}[/]")
                continue

        response = result.get("final_response", "Sorry, I could not process that.")
        classification = result.get("classification", {})
        iterations = result.get("iterations", 0)
        flagged = result.get("output_flagged", False)

        console.print(f"\n[bold blue]Agent:[/] {response}")
        console.print(
            f"[dim]intent={classification.get('intent','?')} | "
            f"urgency={classification.get('urgency','?')} | "
            f"sentiment={classification.get('sentiment','?')} | "
            f"react_steps={iterations}"
            + (" | ⚠️ flagged" if flagged else "")
            + "[/]\n"
        )


if __name__ == "__main__":
    main()
