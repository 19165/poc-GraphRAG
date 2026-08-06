import sys
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.markdown import Markdown

from src.routing import QueryRouter, RouteType
from src.retrieval import GraphRetriever, VectorRetriever
from src.generation import AnswerBuilder

class GraphRAGApplication:
    """
    Encapsulates the state and pipeline of the Graph RAG system.
    Follows SRP by managing only the orchestration of the sub-components.
    """
    def __init__(self):
        self.console = Console()
        
        # Initialize components lazily or upfront
        with self.console.status("[bold green]Initializing models and databases...[/bold green]"):
            self.router = QueryRouter()
            self.graph_retriever = GraphRetriever()
            self.vector_retriever = VectorRetriever()
            self.answer_builder = AnswerBuilder()
            
    def run(self):
        self.console.print(Panel.fit("[bold blue]Welcome to Graph RAG Enterprise[/bold blue]\nType 'exit' or 'quit' to stop.", border_style="blue"))
        
        while True:
            try:
                query = Prompt.ask("\n[bold yellow]Ask a question[/bold yellow]")
                
                # Guard clauses
                if not query.strip():
                    self.console.print("[red]Please enter a valid question.[/red]")
                    continue
                    
                if query.lower() in ['exit', 'quit']:
                    self.console.print("[green]Goodbye![/green]")
                    break
                
                self._process_query(query)
                
            except KeyboardInterrupt:
                self.console.print("\n[green]Goodbye![/green]")
                sys.exit(0)
            except Exception as e:
                self.console.print(f"[bold red]An error occurred:[/bold red] {e}")
                
    def _process_query(self, query: str):
        graph_results = []
        vector_results = []
        
        with self.console.status("[bold cyan]Routing query...[/bold cyan]") as status:
            route = self.router.route_query(query)
            self.console.print(f"[dim]Routed to: {route.value}[/dim]")
            
            if route in [RouteType.GRAPH, RouteType.BOTH]:
                status.update("[bold magenta]Retrieving from Graph...[/bold magenta]")
                graph_results = self.graph_retriever.retrieve(query)
                self.console.print(f"[dim]Graph retrieved {len(graph_results)} paths.[/dim]")
                
            if route in [RouteType.VECTOR, RouteType.BOTH]:
                status.update("[bold yellow]Retrieving from Vector DB...[/bold yellow]")
                vector_results = self.vector_retriever.retrieve(query)
                self.console.print(f"[dim]Vector retrieved {len(vector_results)} chunks.[/dim]")
                
            status.update("[bold green]Generating grounded answer...[/bold green]")
            final_answer = self.answer_builder.build_answer(query, graph_results, vector_results)
            
        self.console.print(Panel(Markdown(final_answer), title="Answer", border_style="green"))


if __name__ == "__main__":
    app = GraphRAGApplication()
    app.run()
