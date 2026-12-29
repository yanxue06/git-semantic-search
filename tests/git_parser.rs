use git_semantic::git::{GitError, RepositoryParser};
use git2::{ObjectType, Repository, Signature};
use std::fs;
use tempfile::TempDir;

fn create_test_repo_with_commits(num_commits: usize, include_file_changes: bool) -> TempDir {
    let dir = TempDir::new().unwrap();
    let repo = Repository::init(dir.path()).unwrap();

    let sig = Signature::now("Test Author", "test@example.com").unwrap();

    for i in 0..num_commits {
        if include_file_changes {
            let filename = format!("file_{i}.txt");
            fs::write(dir.path().join(&filename), format!("content {i}")).unwrap();
            let mut index = repo.index().unwrap();
            index.add_path(std::path::Path::new(&filename)).unwrap();
            index.write().unwrap();
        }

        let tree_id = repo.index().unwrap().write_tree().unwrap();
        let tree = repo.find_tree(tree_id).unwrap();

        let message = match i % 3 {
            0 => format!("feat: add feature {i}"),
            1 => format!("fix: resolve bug {i}"),
            _ => format!("refactor: clean up module {i}"),
        };

        if i == 0 {
            repo.commit(Some("HEAD"), &sig, &sig, &message, &tree, &[])
                .unwrap();
        } else {
            let head = repo.head().unwrap().peel_to_commit().unwrap();
            repo.commit(Some("HEAD"), &sig, &sig, &message, &tree, &[&head])
                .unwrap();
        }
    }

    dir
}

#[test]
fn test_parse_commits_returns_all() {
    let dir = create_test_repo_with_commits(5, true);
    let parser = git_semantic::git::RepositoryParser::new(dir.path()).unwrap();
    let commits = parser.parse_commits(false).unwrap();
    assert_eq!(commits.len(), 5);
}

#[test]
fn test_parse_commits_order_is_newest_first() {
    let dir = create_test_repo_with_commits(3, true);
    let parser = git_semantic::git::RepositoryParser::new(dir.path()).unwrap();
    let commits = parser.parse_commits(false).unwrap();
    // Revwalk with TIME sorting returns newest first
    assert!(
        commits[0].message.contains("2"),
        "first commit should be newest: {}",
        commits[0].message
    );
}

#[test]
fn test_parse_commits_includes_author() {
    let dir = create_test_repo_with_commits(1, true);
    let parser = git_semantic::git::RepositoryParser::new(dir.path()).unwrap();
    let commits = parser.parse_commits(false).unwrap();
    assert_eq!(commits[0].author, "Test Author");
}

#[test]
fn test_parse_commits_includes_diff_when_requested() {
    let dir = create_test_repo_with_commits(2, true);
    let parser = git_semantic::git::RepositoryParser::new(dir.path()).unwrap();

    let without_diff = parser.parse_commits(false).unwrap();
    assert!(without_diff[0].diff_summary.is_empty());

    let with_diff = parser.parse_commits(true).unwrap();
    assert!(!with_diff[0].diff_summary.is_empty());
}

#[test]
fn test_a_latin_1_commit_keeps_its_message_and_author() {
    let dir = create_test_repo_with_commits(1, true);
    let repo = Repository::open(dir.path()).unwrap();
    let head = repo.head().unwrap().peel_to_commit().unwrap();

    // \xe9 is é in Latin-1, and not valid UTF-8 on its own.
    let mut raw = format!("tree {}\nparent {}\n", head.tree_id(), head.id()).into_bytes();
    raw.extend(b"author Ren\xe9 <rene@example.com> 1700000000 +0000\n");
    raw.extend(b"committer Ren\xe9 <rene@example.com> 1700000000 +0000\n");
    raw.extend(b"\nparse caf\xe9 menus from YAML\n");
    let oid = repo.odb().unwrap().write(ObjectType::Commit, &raw).unwrap();
    repo.head().unwrap().set_target(oid, "latin-1").unwrap();

    let commits = RepositoryParser::new(dir.path())
        .unwrap()
        .parse_commits(false)
        .unwrap();
    assert!(commits[0].message.ends_with("menus from YAML\n"));
    assert!(commits[0].author.starts_with("Ren"));
}

#[test]
fn test_a_repository_without_commits_is_its_own_error() {
    let dir = TempDir::new().unwrap();
    Repository::init(dir.path()).unwrap();

    let parser = RepositoryParser::new(dir.path()).unwrap();
    assert!(matches!(parser.parse_commits(false), Err(GitError::NoHead)));
}

#[test]
fn test_parser_invalid_path() {
    let result =
        git_semantic::git::RepositoryParser::new(std::path::Path::new("/nonexistent/path"));
    assert!(result.is_err());
}

#[test]
fn test_commit_hash_is_full_length() {
    let dir = create_test_repo_with_commits(1, true);
    let parser = git_semantic::git::RepositoryParser::new(dir.path()).unwrap();
    let commits = parser.parse_commits(false).unwrap();
    assert_eq!(commits[0].hash.len(), 40, "hash should be full 40-char SHA");
}

#[test]
fn test_commit_date_is_set() {
    let dir = create_test_repo_with_commits(1, true);
    let parser = git_semantic::git::RepositoryParser::new(dir.path()).unwrap();
    let commits = parser.parse_commits(false).unwrap();
    // Date should be recent (within the last minute)
    let now = chrono::Utc::now();
    let diff = now - commits[0].date;
    assert!(diff.num_seconds() < 60, "commit date should be recent");
}
