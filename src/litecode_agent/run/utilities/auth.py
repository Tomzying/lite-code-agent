"""Explicit account management, shared by CLI and interactive command handlers."""

import typer

from litecode_agent.auth.storage import CredentialStore

app = typer.Typer(help="Manage local ChatGPT connections.", no_args_is_help=True)


def account_action(action: str, profile: str = "default", notify=print) -> None:
    store = CredentialStore()
    if action == "login":
        from litecode_agent.auth.chatgpt import login

        login(profile, notify=notify)
    elif action == "logout":
        from litecode_agent.auth.chatgpt import logout

        logout(profile, notify=notify)
    elif action in {"status", "account"}:
        data = store.load(profile)
        notify(f"ChatGPT profile: {profile} · " + ("Connected · using ChatGPT plan" if data.get("access_token") else "Disconnected"))
        notify("Saved profiles: " + (", ".join(store.profiles()) or "none"))
        notify("Manage access and usage: https://chatgpt.com/settings/usage")
    else:
        raise ValueError(f"Unknown account action: {action}")


@app.command()
def login(profile: str = typer.Argument("default")) -> None:
    account_action("login", profile)


@app.command()
def logout(profile: str = typer.Argument("default")) -> None:
    account_action("logout", profile)


@app.command()
def status(profile: str = typer.Argument("default")) -> None:
    account_action("status", profile)
