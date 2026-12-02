"""Account setup must preserve passwords and never switch to unverified access."""

from pathlib import Path
from unittest.mock import Mock

from dotenv import dotenv_values
import pytest

from scripts import setup_shared_mlflow_accounts as accounts


class Server:
    def __init__(self):
        self.users = {"admin": {"username": "admin", "is_admin": True}}
        self.passwords = {"admin": "test-admin-password"}
        self.permissions = {}
        self.writes = []
        self.reject_login = None

    def client(self, uri, username, password):
        client = Mock(uri=uri, auth=(username, password))

        def request(method, path, **kwargs):
            if (
                self.passwords.get(username) != password
                or username == self.reject_login
            ):
                raise RuntimeError("HTTP 401")
            if method != "GET":
                self.writes.append((path, kwargs["json"]))
            if path == accounts.USERS + "/current":
                return {"user": self.users[username]}
            if path == accounts.USERS + "/list":
                return {"users": list(self.users.values())}
            if path.endswith("/experiments/get-by-name") or path.endswith(
                "/experiments/get"
            ):
                return {
                    "experiment": {
                        "experiment_id": "2",
                        "name": "legal-aid-rag-shared",
                        "lifecycle_stage": "active",
                    }
                }
            if path == accounts.USERS + "/create":
                data = kwargs["json"]
                name = data["username"]
                self.users[name] = {"username": name, "is_admin": False}
                self.passwords[name] = data["password"]
                return {"user": self.users[name]}
            if path == accounts.PERMISSIONS + "/grant":
                data = kwargs["json"]
                assert data["resource_type"] == "experiment"
                assert data["resource_id"] == "2"
                self.permissions[data["username"]] = data["permission"]
                return {}
            raise AssertionError((method, path))

        client.request.side_effect = request
        client.permission.side_effect = lambda name, experiment_id: {
            "permission": self.permissions.get(name, "READ"),
            "allowed": self.permissions.get(name) == "EDIT",
        }
        return client


@pytest.fixture
def server(monkeypatch):
    server = Server()
    monkeypatch.setattr(accounts, "AccountClient", server.client)
    return server


def setup(server, root, **kwargs):
    return accounts.setup_accounts(
        server.client("https://mlflow.example", "admin", "test-admin-password"),
        root=root,
        experiment_name="legal-aid-rag-shared",
        **kwargs,
    )


def test_status_does_not_write_accounts_or_passwords(server, tmp_path):
    report = setup(server, tmp_path)
    assert all(not entry["exists"] for entry in report["accounts"])
    assert server.writes == []
    assert not (tmp_path / "output").exists()


def test_provision_and_rerun_preserve_passwords_and_unrelated_env(server, tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "MLFLOW_TRACKING_USERNAME=admin\n"
        "MLFLOW_TRACKING_PASSWORD=test-admin-password\n"
        "GROQ_API_KEY=keep-this-value\n",
        encoding="utf-8",
    )
    report = setup(server, tmp_path, apply=True, use_local_user="aadesh")
    assert [entry["username"] for entry in report["accounts"]] == list(accounts.TEAM)
    assert all(entry["is_admin"] is False for entry in report["accounts"])
    assert server.permissions == {name: "EDIT" for name in accounts.TEAM}
    assert len({server.passwords[name] for name in accounts.TEAM}) == 3
    values = dotenv_values(env)
    assert values["MLFLOW_TRACKING_USERNAME"] == "aadesh"
    assert values["MLFLOW_TRACKING_PASSWORD"] == server.passwords["aadesh"]
    assert values["GROQ_API_KEY"] == "keep-this-value"
    recovery = dotenv_values(report["admin_recovery_file"])
    assert recovery["MLFLOW_TRACKING_PASSWORD"] == "test-admin-password"
    assert "GROQ_API_KEY" not in recovery
    passwords = dict(server.passwords)
    report = setup(server, tmp_path, apply=True)
    assert server.passwords == passwords
    assert all(entry["action"] == "reused" for entry in report["accounts"])
    assert len([path for path, _ in server.writes if path.endswith("/create")]) == 3
    for entry in report["accounts"]:
        assert (
            dotenv_values(entry["credentials_file"])["MLFLOW_TRACKING_PASSWORD"]
            == (server.passwords[entry["username"]])
        )


def test_failed_login_leaves_local_env_unchanged_and_password_recoverable(
    server, tmp_path
):
    env = tmp_path / ".env"
    original = "MLFLOW_TRACKING_USERNAME=admin\n"
    env.write_text(original, encoding="utf-8")
    server.reject_login = "karam"
    with pytest.raises(RuntimeError, match="401"):
        setup(server, tmp_path, apply=True, use_local_user="aadesh")
    assert env.read_text(encoding="utf-8") == original
    saved = dotenv_values(tmp_path / "output/mlflow-team-credentials/karam.env")
    assert saved["MLFLOW_TRACKING_PASSWORD"] == server.passwords["karam"]
    server.reject_login = None
    report = setup(server, tmp_path, apply=True)
    assert report["accounts"][0]["action"] == "reused"


def test_existing_admin_team_name_aborts_before_mutation(server, tmp_path):
    server.users["aadesh"] = {"username": "aadesh", "is_admin": True}
    with pytest.raises(RuntimeError, match="existing admin"):
        setup(server, tmp_path, apply=True)
    assert server.writes == []
    assert not (tmp_path / "output").exists()


def test_existing_user_without_saved_password_is_not_reset(server, tmp_path):
    server.users["karam"] = {"username": "karam", "is_admin": False}
    with pytest.raises(RuntimeError, match="password was left unchanged"):
        setup(server, tmp_path, apply=True)
    assert server.writes == []


def test_raw_api_error_body_is_never_in_exception(monkeypatch):
    response = Mock(status_code=400, text="secret-submitted-password")
    monkeypatch.setattr(accounts.requests, "request", Mock(return_value=response))
    client = accounts.AccountClient("https://mlflow.example", "admin", "secret")
    with pytest.raises(RuntimeError, match="HTTP 400") as error:
        client.request("POST", accounts.USERS + "/create")
    assert "secret" not in str(error.value)


@pytest.mark.parametrize(
    "uri",
    [
        "http://mlflow.example",
        "https://user:secret@mlflow.example",
        "https://mlflow.example/#/experiments/2",
        "https://mlflow.example?secret=1",
    ],
)
def test_credentials_require_https_root_without_embedded_secrets(uri):
    with pytest.raises(ValueError, match="HTTPS root URL"):
        accounts.AccountClient(uri, "admin", "secret")


def test_credentials_survive_dotenv_special_characters(tmp_path):
    path = Path(tmp_path) / "credentials.env"
    values = {"MLFLOW_TRACKING_PASSWORD": "quote'backslash\\dollar${VALUE}hash#"}
    accounts.save_credentials(path, values)
    assert dict(dotenv_values(path, interpolate=False)) == values
    with pytest.raises(FileExistsError):
        accounts.save_credentials(path, {"MLFLOW_TRACKING_PASSWORD": "replacement"})
