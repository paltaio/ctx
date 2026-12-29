use std::fs;
use std::os::unix::fs::symlink;

use super::*;
use crate::tools::args::{ReadArgs, WriteArgs};
use crate::tools::{read, write};

struct Dir {
    tmp: tempfile::TempDir,
    ledger: Ledger,
}

impl Dir {
    fn new() -> Self {
        Self {
            tmp: tempfile::tempdir().expect("temp dir"),
            ledger: Ledger::default(),
        }
    }

    fn path(&self) -> &Path {
        self.tmp.path()
    }

    /// Writes `name` and reads it into the ledger.
    fn file(&mut self, name: &str, content: impl AsRef<[u8]>) {
        fs::write(self.path().join(name), content).expect("write");
        let args = ReadArgs {
            path: name.into(),
            offset: 1,
            limit: 1,
        };
        let _ = read::run(&args, self.tmp.path(), &mut self.ledger, 1);
    }

    fn edit(&mut self, name: &str, old: &str, new: &str, all: bool) -> Result<String, String> {
        let args = EditArgs {
            path: name.into(),
            old_string: old.into(),
            new_string: new.into(),
            replace_all: all,
        };
        run(&args, self.tmp.path(), &mut self.ledger)
    }

    fn content(&self, name: &str) -> String {
        fs::read_to_string(self.path().join(name)).expect("read")
    }
}

#[test]
fn an_exact_unique_match_is_replaced() {
    let mut dir = Dir::new();
    dir.file("a.txt", "one\ntwo\nthree\n");
    assert_eq!(
        dir.edit("a.txt", "two", "2\n2b", false),
        Ok("Edited a.txt: 1 replacement(s) at line(s) 2".into())
    );
    assert_eq!(dir.content("a.txt"), "one\n2\n2b\nthree\n");
    assert_eq!(
        dir.edit("a.txt", "three", "3", false),
        Ok("Edited a.txt: 1 replacement(s) at line(s) 4".into())
    );
}

#[test]
fn several_matches_need_replace_all_and_list_their_lines() {
    let mut dir = Dir::new();
    dir.file("a.txt", "x\ny\nx\n");
    assert_eq!(
        dir.edit("a.txt", "x", "z", false),
        Err("old_string matches 2 times (lines 1, 3); add surrounding lines to make it unique or set replace_all.".into())
    );
    assert_eq!(
        dir.edit("a.txt", "x", "z\nz", true),
        Ok("Edited a.txt: 2 replacement(s) at line(s) 1, 4".into())
    );
    assert_eq!(dir.content("a.txt"), "z\nz\ny\nz\nz\n");
}

#[test]
fn ambiguous_matches_share_the_replacement_and_leave_the_file_intact() {
    let mut dir = Dir::new();
    let body = "x\n".repeat(128);
    let new = "y".repeat(32 << 10);
    fs::write(dir.path().join("a"), &body).expect("file");
    let error = dir.edit("a", "x", &new, false).expect_err("ambiguous");
    assert!(error.starts_with("old_string matches 128 times"));
    assert_eq!(dir.content("a"), body);
    let (_, matches) = find(&body, "x", &new, false, false, State::Unread);
    assert!(matches.kept.len() <= LISTED_LINES + 1);
    assert!(
        matches
            .kept
            .iter()
            .all(|m| m.replacement.as_ptr() == new.as_ptr())
    );
}

#[test]
fn line_lists_stop_at_ten() {
    let mut dir = Dir::new();
    dir.file("a.txt", "k\n".repeat(12));
    assert_eq!(
        dir.edit("a.txt", "k", "v", false),
        Err("old_string matches 12 times (lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ...); add surrounding lines to make it unique or set replace_all.".into())
    );
    assert_eq!(
        dir.edit("a.txt", "k", "v", true),
        Ok("Edited a.txt: 12 replacement(s) at line(s) 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ...".into())
    );
}

#[test]
fn trailing_whitespace_is_forgiven_line_by_line() {
    let mut dir = Dir::new();
    dir.file("a.txt", "keep\nfoo  \nbar\t\nkeep\n");
    assert_eq!(
        dir.edit("a.txt", "foo\nbar\n", "baz\n", false),
        Ok("Edited a.txt: 1 replacement(s) at line(s) 2\nNote: old_string matched only after trailing whitespace normalization; check the result.".into())
    );
    assert_eq!(dir.content("a.txt"), "keep\nbaz\nkeep\n");
}

#[test]
fn a_blank_last_line_of_old_string_belongs_to_the_window() {
    let mut dir = Dir::new();
    dir.file("a.txt", "a  \n\nc\n");
    assert_eq!(
        dir.edit("a.txt", "a\n\n", "b\n\n", false),
        Ok("Edited a.txt: 1 replacement(s) at line(s) 1\nNote: old_string matched only after trailing whitespace normalization; check the result.".into())
    );
    assert_eq!(dir.content("a.txt"), "b\n\nc\n");
    dir.file("b.txt", "a  \r\n\r\nc\r\n");
    assert!(dir.edit("b.txt", "a\n\n", "b\n\n", false).is_ok());
    assert_eq!(dir.content("b.txt"), "b\r\n\r\nc\r\n");
}

#[test]
fn an_indentation_offset_is_carried_into_the_replacement() {
    let mut dir = Dir::new();
    dir.file("a.py", "def f():\n    if x:\n        y()\n    return\n");
    assert_eq!(
        dir.edit("a.py", "if x:\n    y()\n", "if z:\n    w()\n    v()\n", false),
        Ok("Edited a.py: 1 replacement(s) at line(s) 2\nNote: old_string matched only after indentation offset normalization; check the result.".into())
    );
    assert_eq!(
        dir.content("a.py"),
        "def f():\n    if z:\n        w()\n        v()\n    return\n"
    );
}

#[test]
fn an_indentation_offset_must_be_the_same_on_every_line() {
    let mut dir = Dir::new();
    dir.file("a.py", "    if x:\n    y()\n");
    assert!(
        dir.edit("a.py", "if x:\n        y()", "z", false)
            .expect_err("no pass matches")
            .starts_with("old_string not found in a.py.")
    );
}

#[test]
fn typographic_quotes_dashes_and_spaces_match_their_ascii_forms() {
    let mut dir = Dir::new();
    dir.file(
        "a.md",
        "say \u{201c}hi\u{201d} \u{2014} it\u{2019}s\u{a0}fine\nnext\n",
    );
    assert_eq!(
        dir.edit("a.md", "say \"hi\" - it's fine", "said", false),
        Ok("Edited a.md: 1 replacement(s) at line(s) 1\nNote: old_string matched only after Unicode equivalence normalization; check the result.".into())
    );
    assert_eq!(dir.content("a.md"), "said\nnext\n");
}

#[test]
fn matches_after_a_pass_name_it_in_the_error() {
    let mut dir = Dir::new();
    dir.file("a.txt", "a \nb\na\t\n");
    assert_eq!(
        dir.edit("a.txt", "a\n", "c\n", false),
        Err("old_string matches 2 times after trailing whitespace normalization (lines 1, 3); add surrounding lines to make it unique or set replace_all.".into())
    );
}

#[test]
fn crlf_files_take_crlf_text_and_keep_their_bom() {
    let mut dir = Dir::new();
    dir.file("a.txt", "\u{feff}one\r\ntwo\r\nthree\r\n");
    assert_eq!(
        dir.edit("a.txt", "one\ntwo", "1\n2", false),
        Ok("Edited a.txt: 1 replacement(s) at line(s) 1".into())
    );
    assert_eq!(dir.content("a.txt"), "\u{feff}1\r\n2\r\nthree\r\n");
    assert_eq!(
        dir.edit("a.txt", "three  \n", "3\n", false),
        Ok("Edited a.txt: 1 replacement(s) at line(s) 3\nNote: old_string matched only after trailing whitespace normalization; check the result.".into())
    );
    assert_eq!(dir.content("a.txt"), "\u{feff}1\r\n2\r\n3\r\n");
}

#[test]
fn a_miss_shows_the_closest_line() {
    let mut dir = Dir::new();
    dir.file(
        "a.rs",
        "fn main() {\n    let total = 1;\n    let count = 2;\n}\n",
    );
    assert_eq!(
        dir.edit("a.rs", "\n  let totl = 1;", "x", false),
        Err("old_string not found in a.rs. It must match the file exactly, including whitespace and indentation. Read the file again and copy the text.\nClosest line (2):     let total = 1;".into())
    );
    assert_eq!(
        dir.edit("a.rs", "something else entirely", "x", false),
        Err("old_string not found in a.rs. It must match the file exactly, including whitespace and indentation. Read the file again and copy the text.".into())
    );
}

#[test]
fn ties_go_to_the_first_line_and_long_targets_get_no_hint() {
    let mut dir = Dir::new();
    dir.file("a.txt", "abcd\nabce\n");
    let error = dir.edit("a.txt", "abcf", "x", false).expect_err("no match");
    assert!(error.ends_with("\nClosest line (1): abcd"), "{error}");
    let long = "q".repeat(501);
    dir.file("b.txt", format!("{long}\n"));
    let error = dir
        .edit("b.txt", &format!("{long}x"), "x", false)
        .expect_err("no match");
    assert!(!error.contains("Closest line"), "{error}");
}

#[test]
fn files_over_20000_lines_get_no_hint() {
    let mut dir = Dir::new();
    dir.file("a.txt", "line\n".repeat(20_001));
    let error = dir.edit("a.txt", "lime", "x", false).expect_err("no match");
    assert!(!error.contains("Closest line"), "{error}");
}

#[test]
fn the_hint_shows_200_characters_of_the_line() {
    let line = "w".repeat(300);
    assert_eq!(
        closest_line(&format!("{line}\n"), &"w".repeat(299)),
        Some((1, "w".repeat(200)))
    );
}

#[test]
fn the_distance_agrees_with_the_full_table() {
    fn full(a: &[char], b: &[char]) -> usize {
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        for (i, ca) in a.iter().enumerate() {
            let mut cur = vec![i + 1; b.len() + 1];
            for (j, cb) in b.iter().enumerate() {
                cur[j + 1] = (prev[j] + usize::from(ca != cb))
                    .min(prev[j + 1] + 1)
                    .min(cur[j] + 1);
            }
            prev = cur;
        }
        prev[b.len()]
    }
    let words = [
        "",
        "a",
        "kitten",
        "sitting",
        "flaw",
        "lawn",
        "intention",
        "execution",
        "abcdef",
        "azced",
        "let total = 1;",
        "let totl = 1;",
    ];
    for a in words {
        for b in words {
            let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
            let d = full(&a, &b);
            for bound in 0..12 {
                let expected = (d <= bound).then_some(d);
                assert_eq!(distance(&a, &b, bound), expected, "{a:?} {b:?} {bound}");
            }
        }
    }
}

#[test]
fn checks_before_matching_have_their_own_texts() {
    let mut dir = Dir::new();
    assert_eq!(
        dir.edit("nope", "a", "b", false),
        Err("file not found: nope".into())
    );
    symlink(dir.path().join("gone"), dir.path().join("link")).expect("symlink");
    assert_eq!(
        dir.edit("link", "a", "b", false),
        Err("link is a symlink to a missing file".into())
    );
    fs::create_dir(dir.path().join("d")).expect("mkdir");
    assert_eq!(
        dir.edit("d", "a", "b", false),
        Err("d is a directory".into())
    );
    nix::unistd::mkfifo(&dir.path().join("fifo"), nix::sys::stat::Mode::S_IRWXU).expect("mkfifo");
    assert_eq!(
        dir.edit("fifo", "a", "b", false),
        Err("fifo is not a regular file; use shell".into())
    );
    dir.file("latin1", b"caf\xe9\n");
    assert_eq!(
        dir.edit("latin1", "caf", "x", false),
        Err("latin1 is not valid UTF-8; edit it with shell".into())
    );
    dir.file("big", vec![b'a'; 4 * 1024 * 1024 + 1]);
    assert_eq!(
        dir.edit("big", "a", "b", false),
        Err("big is 4194305 bytes; edit supports files up to 4 MiB".into())
    );
    fs::write(dir.path().join("unread"), "a").expect("write");
    assert_eq!(
        dir.edit("unread", "a", "b", true),
        Err("unread has not been read in this session. Read it before editing.".into())
    );
    dir.file("a.txt", "abc");
    fs::write(dir.path().join("a.txt"), "abcd").expect("change");
    assert_eq!(
        dir.edit("a.txt", "a", "b", true),
        Err("a.txt changed on disk since it was last read. Read it again before editing.".into())
    );
    dir.file("b.txt", "abc");
    assert_eq!(
        dir.edit("b.txt", "a", "a", false),
        Err("old_string and new_string are identical; nothing to change.".into())
    );
    assert_eq!(
        dir.edit("b.txt", "", "b", false),
        Err("old_string is empty; use write to create or replace a whole file.".into())
    );
}

#[test]
fn an_edit_through_a_symlink_replaces_the_target_and_updates_the_ledger() {
    let mut dir = Dir::new();
    dir.file("real.txt", "one\n");
    symlink(dir.path().join("real.txt"), dir.path().join("link.txt")).expect("symlink");
    assert_eq!(
        dir.edit("link.txt", "one", "two", false),
        Ok("Edited link.txt: 1 replacement(s) at line(s) 1".into())
    );
    assert!(
        fs::symlink_metadata(dir.path().join("link.txt"))
            .expect("lstat")
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        dir.edit("real.txt", "two", "three", false),
        Ok("Edited real.txt: 1 replacement(s) at line(s) 1".into())
    );
    assert_eq!(dir.content("real.txt"), "three\n");
}

#[test]
fn an_unread_exact_unique_edit_runs_without_unlocking_write_or_fuzzy_passes() {
    let mut dir = Dir::new();
    fs::write(dir.path().join("u.txt"), "one\ntwo  \nthree\n").expect("write");
    assert_eq!(
        dir.edit("u.txt", "one", "1", false),
        Ok("Edited u.txt: 1 replacement(s) at line(s) 1".into())
    );
    assert_eq!(dir.content("u.txt"), "1\ntwo  \nthree\n");
    assert_eq!(
        dir.edit("u.txt", "two\n", "2\n", false),
        Err("u.txt has not been read in this session. Read it before editing.".into())
    );
    assert_eq!(
        dir.edit("u.txt", "three", "3", true),
        Err("u.txt has not been read in this session. Read it before editing.".into())
    );
    assert_eq!(
        write::run(
            &WriteArgs {
                path: "u.txt".into(),
                content: "wiped".into(),
            },
            dir.tmp.path(),
            &mut dir.ledger,
        ),
        Err("u.txt has not been read in this session. Read it before editing.".into())
    );
}

#[test]
fn an_unread_file_reports_missing_and_ambiguous_exact_matches() {
    let mut dir = Dir::new();
    fs::write(dir.path().join("a"), "one\ntwo\none\n").expect("write");
    assert!(
        dir.edit("a", "gone", "new", false)
            .expect_err("missing")
            .starts_with("old_string not found in a.")
    );
    assert_eq!(
        dir.edit("a", "one", "new", false),
        Err("old_string matches 2 times (lines 1, 3); add surrounding lines to make it unique or set replace_all.".into())
    );
    assert_eq!(dir.content("a"), "one\ntwo\none\n");
}

#[test]
fn an_unread_edit_refuses_to_write_in_place_through_a_hard_link() {
    let mut dir = Dir::new();
    fs::write(dir.path().join("a"), "one").expect("write");
    fs::hard_link(dir.path().join("a"), dir.path().join("b")).expect("link");
    assert_eq!(
        dir.edit("a", "one", "new", false),
        Err("a changed on disk since it was last read. Read it again before editing.".into())
    );
    assert_eq!(dir.content("a"), "one");
    assert_eq!(dir.content("b"), "one");
}

#[test]
fn a_stale_edit_requires_one_exact_match_and_leaves_the_new_inode_unread() {
    let mut dir = Dir::new();
    dir.file("a", "one\ntwo  \n");
    fs::write(dir.path().join("a"), "one\ntwo  \none\n").expect("external change");
    for (old, all) in [
        ("one", false),
        ("two\n", false),
        ("two", true),
        ("gone", false),
    ] {
        assert_eq!(
            dir.edit("a", old, "new", all),
            Err("a changed on disk since it was last read. Read it again before editing.".into())
        );
    }
    assert_eq!(
        dir.edit("a", "two", "new", false),
        Ok("Edited a: 1 replacement(s) at line(s) 2\nNote: a changed on disk since your last read; exact match applied.".into())
    );
    assert_eq!(dir.content("a"), "one\nnew  \none\n");
    assert_eq!(
        dir.ledger
            .state(&fs::metadata(dir.path().join("a")).expect("stat")),
        State::Unread
    );
}

#[test]
fn current_edits_scan_non_overlapping_exact_matches() {
    for all in [false, true] {
        let mut dir = Dir::new();
        dir.file("a", "ababa");
        dir.edit("a", "aba", "x", all).expect("first match");
        assert_eq!(dir.content("a"), "xba");
    }
}

#[test]
fn stale_and_unread_edits_reject_overlapping_exact_matches() {
    for stale in [false, true] {
        let mut dir = Dir::new();
        if stale {
            dir.file("a", "old");
        }
        fs::write(dir.path().join("a"), "ababa").expect("change");
        let error = dir.edit("a", "aba", "x", false).expect_err("ambiguous");
        if stale {
            assert!(error.contains("changed on disk"));
        } else {
            assert!(error.contains("matches 2 times"));
        }
        assert_eq!(dir.content("a"), "ababa");
    }
}
