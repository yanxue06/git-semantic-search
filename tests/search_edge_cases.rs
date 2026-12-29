//! Searches that used to crash, or fail for a reason that had nothing to do
//! with them.
//!
//! These drive the binary with the tiny model from `tests/fixtures`, so nothing
//! touches the network. Each test gets its own HOME, which Windows ignores,
//! hence Unix only.
#![cfg(unix)]

use git_semantic::git::CommitInfo;
use git_semantic::index::{IndexEntry, IndexStorage, SemanticIndex};
use git2::{Repository, Signature};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

const COMMITS: [&str; 3] = [
    "add login page",
    "fix memory leak in the parser",
    // The ü is bytes 49 and 50, the spot where the debug log cuts its preview.
    "write down how the release works for folks from Zürich",
];

struct Sandbox {
    home: TempDir,
    repo: TempDir,
}

impl Sandbox {
    /// Three commits, indexed with a private copy of the tiny model.
    fn new() -> Self {
        let sandbox = Self {
            home: TempDir::new().unwrap(),
            repo: TempDir::new().unwrap(),
        };
        commit_all(sandbox.repo.path());

        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-mean");
        fs::create_dir_all(sandbox.model().join("1_Pooling")).unwrap();
        for file in ["model.onnx", "tokenizer.json", "1_Pooling/config.json"] {
            fs::copy(fixture.join(file), sandbox.model().join(file)).unwrap();
        }

        sandbox.ok(&["model", sandbox.model().to_str().unwrap()]);
        sandbox.ok(&["index"]);
        sandbox
    }

    fn model(&self) -> PathBuf {
        self.home.path().join("model")
    }

    fn storage(&self) -> IndexStorage {
        IndexStorage::new(self.repo.path()).unwrap()
    }

    /// The binary with this sandbox as HOME and nowhere to download from.
    fn command(&self, args: &[&str]) -> Command {
        let home = self.home.path();
        let mut command = Command::new(env!("CARGO_BIN_EXE_git-semantic"));
        command
            .args(args)
            .current_dir(self.repo.path())
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join(".config"))
            .env("XDG_DATA_HOME", home.join(".local").join("share"))
            .env("HTTPS_PROXY", "http://127.0.0.1:9")
            .env_remove("RUST_LOG");
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert!(output.status.success(), "{args:?}: {}", stderr(&output));
        String::from_utf8_lossy(&output.stdout).to_string()
    }
}

fn commit_all(dir: &Path) {
    let repo = Repository::init(dir).unwrap();
    let signature = Signature::now("Test Author", "test@example.com").unwrap();
    let tree_id = repo.index().unwrap().write_tree().unwrap();
    let tree = repo.find_tree(tree_id).unwrap();

    for message in COMMITS {
        let mut parents = Vec::new();
        if let Ok(head) = repo.head() {
            parents.push(head.peel_to_commit().unwrap());
        }
        let parents: Vec<&git2::Commit> = parents.iter().collect();
        repo.commit(
            Some("HEAD"),
            &signature,
            &signature,
            message,
            &tree,
            &parents,
        )
        .unwrap();
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).to_string()
}

#[test]
fn asking_for_more_results_than_there_are_commits_returns_them_all() {
    let sandbox = Sandbox::new();

    for count in ["1000", "99999999999999", &usize::MAX.to_string()] {
        let stdout = sandbox.ok(&["search", "login", "-n", count, "--json"]);
        let document: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(document["results"].as_array().unwrap().len(), COMMITS.len());
    }
}

#[test]
fn keyword_search_works_without_a_model() {
    let sandbox = Sandbox::new();
    fs::remove_dir_all(sandbox.model()).unwrap();

    let stdout = sandbox.ok(&["search", "login", "--mode", "lexical"]);
    assert!(stdout.contains("add login page"), "{stdout}");

    // The model was a local folder, so there is nothing to download it from.
    let semantic = sandbox.run(&["search", "login"]);
    assert!(!semantic.status.success());
    assert!(stderr(&semantic).contains("code: E1016"));
    assert!(!stderr(&semantic).contains("Downloading"));
}

#[test]
fn keyword_search_builds_no_graph() {
    let sandbox = Sandbox::new();

    // Enough commits that a semantic search would use the graph.
    let mut index = sandbox.storage().load().unwrap();
    let template = index.entries[0].clone();
    for i in 0..2_100 {
        index.entries.push(IndexEntry {
            commit: CommitInfo {
                hash: format!("{i:040x}"),
                ..template.commit.clone()
            },
            embedding: template.embedding.clone(),
        });
    }
    sandbox.storage().save(&index).unwrap();

    sandbox.ok(&["search", "login", "--mode", "lexical"]);
    assert!(!sandbox.storage().ann_path().exists());

    sandbox.ok(&["search", "login"]);
    assert!(sandbox.storage().ann_path().exists());
}

#[test]
fn a_missing_model_is_downloaded_when_the_index_is_already_there() {
    let sandbox = Sandbox::new();

    // An index the default model built, on a machine that doesn't have it.
    sandbox.ok(&["model", "default"]);
    let index = sandbox.storage().load().unwrap();
    let mut default_index = SemanticIndex::new(
        "bge-small-en-v1.5".to_string(),
        index.last_commit.clone(),
        true,
    );
    default_index.entries = index.entries;
    sandbox.storage().save(&default_index).unwrap();

    let output = sandbox.run(&["search", "login", "--json"]);
    assert!(
        stderr(&output).contains("Downloading embedding model"),
        "{}",
        stderr(&output)
    );
    assert!(output.stdout.is_empty(), "stdout is for the JSON document");
}

#[test]
fn a_model_that_does_not_load_says_how_to_fix_it() {
    let sandbox = Sandbox::new();
    fs::write(sandbox.model().join("model.onnx"), "garbage").unwrap();

    for args in [vec!["search", "login"], vec!["index", "--force"]] {
        let output = sandbox.run(&args);
        assert!(!output.status.success());
        assert!(
            stderr(&output).contains("hint: The ONNX model may be corrupted"),
            "{args:?}: {}",
            stderr(&output)
        );
    }
}

#[test]
fn debug_logging_copes_with_text_that_is_not_ascii() {
    let sandbox = Sandbox::new();

    let output = sandbox
        .command(&["index", "--force", "--quick"])
        .env("RUST_LOG", "git_semantic=debug")
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stderr(&output).contains("Encoding text: write down"));
}

#[test]
fn search_takes_the_short_path_flag_like_every_other_command() {
    let sandbox = Sandbox::new();
    let repo = sandbox.repo.path().to_str().unwrap();

    for args in [
        vec!["stats", "-p", repo],
        vec!["search", "login", "-p", repo],
    ] {
        let output = sandbox
            .command(&args)
            .current_dir(sandbox.home.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}: {}", stderr(&output));
    }
}
