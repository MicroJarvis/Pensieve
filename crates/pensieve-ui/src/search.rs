//! Small dependency-free search helpers shared by Studio's dock views.
//!
//! Search keeps Unicode text case-insensitive and adds a compact table of
//! common Chinese characters so scene labels can be found by pinyin initials
//! or full pinyin without pulling a transliteration crate into the desktop.

#[derive(Clone, Copy)]
struct Pinyin {
    ch: char,
    full: &'static str,
    initial: char,
}

const PINYIN: &[Pinyin] = &[
    Pinyin {
        ch: '场',
        full: "chang",
        initial: 'c',
    },
    Pinyin {
        ch: '景',
        full: "jing",
        initial: 'j',
    },
    Pinyin {
        ch: '资',
        full: "zi",
        initial: 'z',
    },
    Pinyin {
        ch: '产',
        full: "chan",
        initial: 'c',
    },
    Pinyin {
        ch: '历',
        full: "li",
        initial: 'l',
    },
    Pinyin {
        ch: '史',
        full: "shi",
        initial: 's',
    },
    Pinyin {
        ch: '模',
        full: "mo",
        initial: 'm',
    },
    Pinyin {
        ch: '型',
        full: "xing",
        initial: 'x',
    },
    Pinyin {
        ch: '组',
        full: "zu",
        initial: 'z',
    },
    Pinyin {
        ch: '导',
        full: "dao",
        initial: 'd',
    },
    Pinyin {
        ch: '入',
        full: "ru",
        initial: 'r',
    },
    Pinyin {
        ch: '房',
        full: "fang",
        initial: 'f',
    },
    Pinyin {
        ch: '间',
        full: "jian",
        initial: 'j',
    },
    Pinyin {
        ch: '树',
        full: "shu",
        initial: 's',
    },
    Pinyin {
        ch: '车',
        full: "che",
        initial: 'c',
    },
    Pinyin {
        ch: '相',
        full: "xiang",
        initial: 'x',
    },
    Pinyin {
        ch: '机',
        full: "ji",
        initial: 'j',
    },
    Pinyin {
        ch: '训',
        full: "xun",
        initial: 'x',
    },
    Pinyin {
        ch: '练',
        full: "lian",
        initial: 'l',
    },
    Pinyin {
        ch: '数',
        full: "shu",
        initial: 's',
    },
    Pinyin {
        ch: '据',
        full: "ju",
        initial: 'j',
    },
    Pinyin {
        ch: '空',
        full: "kong",
        initial: 'k',
    },
    Pinyin {
        ch: '无',
        full: "wu",
        initial: 'w',
    },
    Pinyin {
        ch: '结',
        full: "jie",
        initial: 'j',
    },
    Pinyin {
        ch: '果',
        full: "guo",
        initial: 'g',
    },
    Pinyin {
        ch: '清',
        full: "qing",
        initial: 'q',
    },
    Pinyin {
        ch: '搜',
        full: "sou",
        initial: 's',
    },
    Pinyin {
        ch: '索',
        full: "suo",
        initial: 's',
    },
    Pinyin {
        ch: '祖',
        full: "zu",
        initial: 'z',
    },
    Pinyin {
        ch: '先',
        full: "xian",
        initial: 'x',
    },
    Pinyin {
        ch: '父',
        full: "fu",
        initial: 'f',
    },
    Pinyin {
        ch: '后',
        full: "hou",
        initial: 'h',
    },
    Pinyin {
        ch: '子',
        full: "zi",
        initial: 'z',
    },
    Pinyin {
        ch: '点',
        full: "dian",
        initial: 'd',
    },
    Pinyin {
        ch: '击',
        full: "ji",
        initial: 'j',
    },
    Pinyin {
        ch: '显',
        full: "xian",
        initial: 'x',
    },
    Pinyin {
        ch: '示',
        full: "shi",
        initial: 's',
    },
    Pinyin {
        ch: '名',
        full: "ming",
        initial: 'm',
    },
    Pinyin {
        ch: '称',
        full: "cheng",
        initial: 'c',
    },
    Pinyin {
        ch: '标',
        full: "biao",
        initial: 'b',
    },
    Pinyin {
        ch: '签',
        full: "qian",
        initial: 'q',
    },
    Pinyin {
        ch: '新',
        full: "xin",
        initial: 'x',
    },
    Pinyin {
        ch: '旧',
        full: "jiu",
        initial: 'j',
    },
    Pinyin {
        ch: '版',
        full: "ban",
        initial: 'b',
    },
    Pinyin {
        ch: '本',
        full: "ben",
        initial: 'b',
    },
    Pinyin {
        ch: '载',
        full: "zai",
        initial: 'z',
    },
    Pinyin {
        ch: '图',
        full: "tu",
        initial: 't',
    },
    Pinyin {
        ch: '片',
        full: "pian",
        initial: 'p',
    },
    Pinyin {
        ch: '文',
        full: "wen",
        initial: 'w',
    },
    Pinyin {
        ch: '件',
        full: "jian",
        initial: 'j',
    },
    Pinyin {
        ch: '组',
        full: "zu",
        initial: 'z',
    },
    Pinyin {
        ch: '可',
        full: "ke",
        initial: 'k',
    },
    Pinyin {
        ch: '见',
        full: "jian",
        initial: 'j',
    },
    Pinyin {
        ch: '隐',
        full: "yin",
        initial: 'y',
    },
    Pinyin {
        ch: '藏',
        full: "cang",
        initial: 'c',
    },
    Pinyin {
        ch: '资',
        full: "zi",
        initial: 'z',
    },
    Pinyin {
        ch: '源',
        full: "yuan",
        initial: 'y',
    },
    Pinyin {
        ch: '拖',
        full: "tuo",
        initial: 't',
    },
    Pinyin {
        ch: '放',
        full: "fang",
        initial: 'f',
    },
    Pinyin {
        ch: '界',
        full: "jie",
        initial: 'j',
    },
    Pinyin {
        ch: '面',
        full: "mian",
        initial: 'm',
    },
];

fn lower(value: &str) -> String {
    value.chars().flat_map(char::to_lowercase).collect()
}

fn pinyin_forms(value: &str) -> (String, String) {
    let mut full = String::new();
    let mut initials = String::new();
    for ch in value.chars() {
        if let Some(item) = PINYIN.iter().find(|item| item.ch == ch) {
            full.push_str(item.full);
            initials.push(item.initial);
        } else {
            full.extend(ch.to_lowercase());
            if ch.is_ascii_alphanumeric() {
                initials.push(ch.to_ascii_lowercase());
            }
        }
    }
    (full, initials)
}

fn subsequence(needle: &str, haystack: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut rest = haystack.chars();
    needle
        .chars()
        .all(|wanted| rest.any(|candidate| candidate == wanted))
}

/// Return true when `query` matches text, pinyin initials, or full pinyin.
/// Matching is case-insensitive and accepts a loose subsequence for pinyin.
pub fn matches(query: &str, value: &str) -> bool {
    let query = lower(query.trim());
    if query.is_empty() {
        return true;
    }
    let value = lower(value);
    if value.contains(&query) {
        return true;
    }
    let (full, initials) = pinyin_forms(&value);
    full.contains(&query)
        || initials.contains(&query)
        || subsequence(&query, &full)
        || subsequence(&query, &initials)
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn ascii_and_unicode_case_are_insensitive() {
        assert!(matches("SCENE", "Scene"));
        assert!(matches("ä", "Äpfel"));
    }

    #[test]
    fn chinese_initials_and_full_pinyin_match() {
        assert!(matches("cj", "场景"));
        assert!(matches("changjing", "场景"));
        assert!(matches("mx", "模型"));
        assert!(matches("moxing", "模型"));
    }
}
