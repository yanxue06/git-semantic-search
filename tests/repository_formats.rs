//! Git 3 plans to create repositories with SHA-256 objects and reftable refs.
//! libgit2 can read both since 2.0.

use git_semantic::git::RepositoryParser;
use std::process::Command;
use tempfile::TempDir;

fn git(dir: &TempDir, args: &[&str]) {
    let output = Command::new("git")
        .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
        .args(args)
        .current_dir(dir.path())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "git {args:?}: {stderr}");
}

fn read_repository_created_with(format: &str) {
    let dir = TempDir::new().unwrap();
    git(&dir, &["init", "--quiet", format]);
    git(&dir, &["commit", "--quiet", "--allow-empty", "-m", "first"]);

    let parser = RepositoryParser::new(dir.path()).unwrap();
    let commits = parser.parse_commits(true).unwrap();
    assert_eq!(commits.len(), 1);
    assert_eq!(commits[0].message.trim_end(), "first");
}

#[test]
fn test_reads_a_repository_with_sha256_objects() {
    read_repository_created_with("--object-format=sha256");
}

#[test]
fn test_reads_a_repository_with_reftable_refs() {
    read_repository_created_with("--ref-format=reftable");
}
