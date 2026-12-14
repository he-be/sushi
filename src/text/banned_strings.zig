//! `banned_strings`: phrases a request's reply may never contain. Before each draw of the reply's content the
//! sampler drops every token that would complete one, so no phrase is ever written (nothing is rolled back).
//!
//! Matching is on bytes, not characters: one Japanese character can straddle two tokens. For a phrase `w` the
//! vocabulary is scanned once into two sets:
//!   1. the tokens that contain `w` anywhere: never drawn;
//!   2. for each `k` in `1 .. w.len-1`, the tokens that START with `w[k..]`: not drawn while the content written so
//!      far ends with `w[0..k]`.
//! A token shorter than `w[k..]` that is only its head stays drawable: once drawn the written content ends with a
//! longer head of `w`, and the next draw's set 2 is the one that stops it. So `w` is never completed.
//!
//! Only content is masked: the thought (`reasoning_content`) is not. `State.observe` follows the think opener and
//! closer, and a reasoning protocol's own boundary (`State.enterContentAt`).

const std = @import("std");

/// At most this many phrases per request.
pub const max_words: usize = 64;
/// Each phrase is 1 ..= this many bytes (UTF-8).
pub const max_word_bytes: usize = 64;
/// Indexes a model keeps for reuse (the same phrases tend to come with every request).
pub const cache_entries: usize = 4;

pub const Fault = enum {
    not_array,
    too_many,
    not_string,
    bad_length,

    pub fn text(self: Fault) []const u8 {
        return switch (self) {
            .not_array => "'banned_strings' must be an array of strings",
            .too_many => std.fmt.comptimePrint("'banned_strings' may have at most {d} strings", .{max_words}),
            .not_string => "'banned_strings' must contain only strings",
            .bad_length => std.fmt.comptimePrint("each 'banned_strings' entry must be 1 to {d} bytes", .{max_word_bytes}),
        };
    }
};

/// Why a request's `banned_strings` is refused, or null when it is well formed. Null (JSON) means absent.
pub fn check(v: std.json.Value) ?Fault {
    const a = switch (v) {
        .null => return null,
        .array => |a| a,
        else => return .not_array,
    };
    if (a.items.len > max_words) return .too_many;
    for (a.items) |item| {
        const s = switch (item) {
            .string => |s| s,
            else => return .not_string,
        };
        if (s.len == 0 or s.len > max_word_bytes) return .bad_length;
    }
    return null;
}

/// The ONE reader of the field (`check` has passed): appends each phrase in the order sent.
pub fn append(allocator: std.mem.Allocator, list: *std.ArrayList([]const u8), v: ?std.json.Value) !void {
    switch (v orelse return) {
        .null => {},
        .array => |a| for (a.items) |item| try list.append(allocator, item.string),
        else => unreachable,
    }
}

/// The phrases' scan of one vocabulary: immutable once built, shared by every request that bans the same phrases
/// (reference counted: a cache eviction never frees one a request still reads).
pub const Index = struct {
    allocator: std.mem.Allocator,
    /// The phrases, in the request's order, as one key: each phrase prefixed by its length byte.
    key: []u8,
    words: []const []const u8,
    /// Set 1 of every phrase, ascending, no duplicates.
    always: []u32,
    /// Set 2: `starts[w][k]` are the tokens that begin with `words[w][k..]` (index 0 is empty).
    starts: [][][]u32,
    refs: std.atomic.Value(u32) = .init(1),

    pub fn build(allocator: std.mem.Allocator, token_bytes: []const ?[]const u8, words_in: []const []const u8) !*Index {
        const self = try allocator.create(Index);
        errdefer allocator.destroy(self);
        self.* = .{ .allocator = allocator, .key = &.{}, .words = &.{}, .always = &.{}, .starts = &.{} };
        errdefer self.freeParts();

        self.key = try keyOf(allocator, words_in);
        // The phrases are views into `key`.
        const words = try allocator.alloc([]const u8, words_in.len);
        self.words = words;
        {
            var at: usize = 0;
            for (words) |*w| {
                const n = self.key[at];
                w.* = self.key[at + 1 .. at + 1 + n];
                at += 1 + n;
            }
        }

        var always: std.ArrayList(u32) = .empty;
        defer always.deinit(allocator);
        const lists = try allocator.alloc([]std.ArrayList(u32), words.len);
        defer allocator.free(lists);
        var made: usize = 0;
        defer for (lists[0..made]) |ls| {
            for (ls) |*l| l.deinit(allocator);
            allocator.free(ls);
        };
        // First bytes a set-2 token can start with, per phrase: skips most of the vocabulary with one bit test.
        const firsts = try allocator.alloc([4]u64, words.len);
        defer allocator.free(firsts);
        for (words, 0..) |w, wi| {
            lists[wi] = try allocator.alloc(std.ArrayList(u32), w.len);
            for (lists[wi]) |*l| l.* = .empty;
            made += 1;
            firsts[wi] = @splat(0);
            for (w[1..]) |c| firsts[wi][c >> 6] |= @as(u64, 1) << @intCast(c & 63);
        }

        for (token_bytes, 0..) |maybe, id| {
            const b = maybe orelse continue;
            if (b.len == 0) continue;
            const tid: u32 = @intCast(id);
            var banned = false;
            for (words) |w| {
                if (std.mem.indexOf(u8, b, w) != null) {
                    banned = true;
                    break;
                }
            }
            if (banned) {
                try always.append(allocator, tid);
                continue;
            }
            for (words, 0..) |w, wi| {
                if (firsts[wi][b[0] >> 6] & (@as(u64, 1) << @intCast(b[0] & 63)) == 0) continue;
                for (1..w.len) |k| {
                    if (std.mem.startsWith(u8, b, w[k..])) try lists[wi][k].append(allocator, tid);
                }
            }
        }

        self.always = try always.toOwnedSlice(allocator);
        const starts = try allocator.alloc([][]u32, words.len);
        for (starts) |*s| s.* = &.{};
        self.starts = starts;
        for (lists, 0..) |ls, wi| {
            starts[wi] = try allocator.alloc([]u32, ls.len);
            for (starts[wi]) |*s| s.* = &.{};
            for (ls, 0..) |*l, k| starts[wi][k] = try l.toOwnedSlice(allocator);
        }
        return self;
    }

    fn freeParts(self: *Index) void {
        const a = self.allocator;
        for (self.starts) |per_word| {
            for (per_word) |ids| a.free(ids);
            a.free(per_word);
        }
        a.free(self.starts);
        a.free(self.always);
        a.free(self.words);
        a.free(self.key);
    }

    pub fn retain(self: *Index) *Index {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *Index) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        const a = self.allocator;
        self.freeParts();
        a.destroy(self);
    }
};

/// The cache key of a phrase list: each phrase prefixed by its length (phrases are at most `max_word_bytes`).
pub fn keyOf(allocator: std.mem.Allocator, words: []const []const u8) ![]u8 {
    var n: usize = 0;
    for (words) |w| {
        std.debug.assert(w.len > 0 and w.len <= max_word_bytes);
        n += 1 + w.len;
    }
    const key = try allocator.alloc(u8, n);
    var at: usize = 0;
    for (words) |w| {
        key[at] = @intCast(w.len);
        @memcpy(key[at + 1 .. at + 1 + w.len], w);
        at += 1 + w.len;
    }
    return key;
}

/// A model's last few indexes, most recently used first. The caller serializes access (the model's token-byte lock).
pub const Cache = struct {
    entries: [cache_entries]?*Index = @splat(null),

    /// A retained index for `words` over `token_bytes`: the cached one, else a new scan (cached, evicting the least
    /// recently used). `hit` tells which.
    pub fn get(self: *Cache, allocator: std.mem.Allocator, token_bytes: []const ?[]const u8, words: []const []const u8, hit: *bool) !*Index {
        const key = try keyOf(allocator, words);
        defer allocator.free(key);
        for (self.entries, 0..) |maybe, i| {
            const e = maybe orelse continue;
            if (!std.mem.eql(u8, e.key, key)) continue;
            std.mem.copyBackwards(?*Index, self.entries[1 .. i + 1], self.entries[0..i]);
            self.entries[0] = e;
            hit.* = true;
            return e.retain();
        }
        const idx = try Index.build(allocator, token_bytes, words);
        if (self.entries[cache_entries - 1]) |old| old.release();
        std.mem.copyBackwards(?*Index, self.entries[1..], self.entries[0 .. cache_entries - 1]);
        self.entries[0] = idx;
        hit.* = false;
        return idx.retain();
    }

    pub fn deinit(self: *Cache) void {
        for (&self.entries) |*e| {
            if (e.*) |idx| idx.release();
            e.* = null;
        }
    }
};

/// One request's progress through its reply: the content written so far (its last bytes), whether the stream is
/// inside a thought, and the counts the request's last log line reports. Owned by the request (`ArmedRequest`);
/// the sampling params point at it.
pub const State = struct {
    index: *Index,
    token_bytes: []const ?[]const u8,
    /// The think markers when they are single tokens: a closer ends the thought, an opener starts one.
    opener_id: ?u32 = null,
    closer_id: ?u32 = null,
    in_think: bool = false,
    /// `generated_ids` consumed by `observe`.
    cursor: usize = 0,
    /// A reasoning protocol's boundary was taken (`enterContentAt`): from there on the stream is content.
    content_entered: bool = false,
    tail: [max_word_bytes - 1]u8 = undefined,
    tail_len: usize = 0,
    /// Ids `apply` turned off at the last draw, so a draw with nothing left can turn them back on.
    flipped: std.ArrayList(u32) = .empty,
    masked_steps: u64 = 0,
    masked_tokens: u64 = 0,
    fallbacks: u64 = 0,
    content_steps: u64 = 0,
    /// Host time spent in `apply`, added by the caller that times it.
    mask_ns: u64 = 0,

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        self.flipped.deinit(allocator);
        self.index.release();
    }

    /// Reads `ids[cursor..]`, the tokens committed since the last call: think markers switch the phase, and a
    /// content token's bytes join the tail.
    pub fn observe(self: *State, ids: []const u32) void {
        while (self.cursor < ids.len) : (self.cursor += 1) {
            const id = ids[self.cursor];
            if (!self.content_entered) {
                if (self.closer_id != null and id == self.closer_id.?) {
                    self.in_think = false;
                    continue;
                }
                if (self.opener_id != null and id == self.opener_id.?) {
                    self.in_think = true;
                    continue;
                }
            }
            if (self.in_think) continue;
            if (id < self.token_bytes.len) if (self.token_bytes[id]) |b| self.push(b);
        }
    }

    /// A reasoning protocol reached its answer at `token_index`: what came before was its thought, what follows is
    /// content, whatever markers it holds. Taken once.
    pub fn enterContentAt(self: *State, token_index: usize) void {
        if (self.content_entered) return;
        self.content_entered = true;
        self.in_think = false;
        self.cursor = @max(self.cursor, token_index);
        self.tail_len = 0;
    }

    pub fn inContent(self: *const State) bool {
        return !self.in_think;
    }

    fn push(self: *State, b: []const u8) void {
        pushTail(&self.tail, &self.tail_len, b);
    }

    /// A row of a speculative verify chunk: the content as it would stand after the chunk's tokens before the row,
    /// moved from the live state (`row`, then `rowObserve` per token) without touching it.
    pub const Row = struct {
        tail: [max_word_bytes - 1]u8 = undefined,
        tail_len: usize = 0,
        in_think: bool = false,
    };

    /// The row at the live state: `observe` the committed tokens first.
    pub fn row(self: *const State) Row {
        var r: Row = .{ .tail_len = self.tail_len, .in_think = self.in_think };
        @memcpy(r.tail[0..self.tail_len], self.tail[0..self.tail_len]);
        return r;
    }

    /// `observe` for one uncommitted token, on `r`.
    pub fn rowObserve(self: *const State, r: *Row, id: u32) void {
        if (!self.content_entered) {
            if (self.closer_id != null and id == self.closer_id.?) {
                r.in_think = false;
                return;
            }
            if (self.opener_id != null and id == self.opener_id.?) {
                r.in_think = true;
                return;
            }
        }
        if (r.in_think) return;
        if (id < self.token_bytes.len) if (self.token_bytes[id]) |b| pushTail(&r.tail, &r.tail_len, b);
    }

    /// `apply` for row `r`: turns off in `mask` every token that would complete a phrase after the row's content,
    /// collecting them in `off`. A row left with no token keeps them (as `undo` does for a serial draw) and returns 0.
    /// The state's counters do not move.
    pub fn rowApply(self: *const State, allocator: std.mem.Allocator, r: *const Row, mask: []bool, off: *std.ArrayList(u32)) !usize {
        off.clearRetainingCapacity();
        if (r.in_think) return 0;
        try turnOffInto(allocator, mask, self.index.always, off);
        const tail = r.tail[0..r.tail_len];
        for (self.index.words, 0..) |w, wi| {
            for (1..w.len) |k| {
                if (k > tail.len) break;
                if (std.mem.endsWith(u8, tail, w[0..k])) try turnOffInto(allocator, mask, self.index.starts[wi][k], off);
            }
        }
        if (off.items.len == 0) return 0;
        if (std.mem.indexOfScalar(bool, mask, true) == null) {
            for (off.items) |id| mask[id] = true;
            off.clearRetainingCapacity();
            return 0;
        }
        return off.items.len;
    }

    pub fn tailBytes(self: *const State) []const u8 {
        return self.tail[0..self.tail_len];
    }

    /// Turns off in `mask` (true keeps an id) every token that would complete a phrase after the content written so
    /// far, and remembers which it turned off. Returns that count; ids already off are left as they are.
    pub fn apply(self: *State, allocator: std.mem.Allocator, mask: []bool) !usize {
        self.flipped.clearRetainingCapacity();
        self.content_steps += 1;
        try self.turnOff(allocator, mask, self.index.always);
        const tail = self.tailBytes();
        for (self.index.words, 0..) |w, wi| {
            for (1..w.len) |k| {
                if (k > tail.len) break;
                if (std.mem.endsWith(u8, tail, w[0..k])) try self.turnOff(allocator, mask, self.index.starts[wi][k]);
            }
        }
        if (self.flipped.items.len > 0) {
            self.masked_steps += 1;
            self.masked_tokens += self.flipped.items.len;
        }
        return self.flipped.items.len;
    }

    fn turnOffInto(allocator: std.mem.Allocator, mask: []bool, ids: []const u32, off: *std.ArrayList(u32)) !void {
        for (ids) |id| {
            if (id >= mask.len or !mask[id]) continue;
            mask[id] = false;
            try off.append(allocator, id);
        }
    }

    fn turnOff(self: *State, allocator: std.mem.Allocator, mask: []bool, ids: []const u32) !void {
        for (ids) |id| {
            if (id >= mask.len or !mask[id]) continue;
            mask[id] = false;
            try self.flipped.append(allocator, id);
        }
    }

    /// Turns back on what the last `apply` turned off: a draw it left with no token keeps going unbanned.
    pub fn undo(self: *State, mask: []bool) void {
        for (self.flipped.items) |id| mask[id] = true;
        self.masked_tokens -= self.flipped.items.len;
        if (self.flipped.items.len > 0) self.masked_steps -= 1;
        self.flipped.clearRetainingCapacity();
        self.fallbacks += 1;
    }
};

fn pushTail(tail: *[max_word_bytes - 1]u8, tail_len: *usize, b: []const u8) void {
    const cap = tail.len;
    if (b.len >= cap) {
        @memcpy(tail[0..cap], b[b.len - cap ..]);
        tail_len.* = cap;
        return;
    }
    const keep = @min(tail_len.*, cap - b.len);
    std.mem.copyForwards(u8, tail[0..keep], tail[tail_len.* - keep .. tail_len.*]);
    @memcpy(tail[keep .. keep + b.len], b);
    tail_len.* = keep + b.len;
}

// ── Tests ──

const testing = std.testing;

/// `n` ASCII letters, a phrase or token of that many bytes.
fn rep(comptime n: usize) [n]u8 {
    return @splat('y');
}

/// Draws greedily, by the order of `prefs` (ids in preference order), the first id the mask keeps; null if none.
fn drawFirst(mask: []const bool, prefs: []const u32) ?u32 {
    for (prefs) |id| if (mask[id]) return id;
    return null;
}

/// Runs `steps` draws over `vocab` with `words` banned, the model preferring `prefs` at each step, and returns the
/// written bytes.
fn simulate(vocab: []const ?[]const u8, words: []const []const u8, prefs: []const []const u32, out: *std.ArrayList(u8)) !void {
    const a = testing.allocator;
    const idx = try Index.build(a, vocab, words);
    var st: State = .{ .index = idx, .token_bytes = vocab };
    defer st.deinit(a);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    const mask = try a.alloc(bool, vocab.len);
    defer a.free(mask);
    for (prefs) |p| {
        st.observe(ids.items);
        @memset(mask, true);
        _ = try st.apply(a, mask);
        const id = drawFirst(mask, p) orelse return error.NothingLeft;
        try ids.append(a, id);
        try out.appendSlice(a, vocab[id].?);
    }
}

test "banned_strings: a phrase that is one token is never drawn, other tokens stay" {
    const vocab = [_]?[]const u8{ "敵", "を退け", "る", "を", "退", "け" };
    const idx = try Index.build(testing.allocator, &vocab, &.{"を退け"});
    var st: State = .{ .index = idx, .token_bytes = &vocab };
    defer st.deinit(testing.allocator);
    var mask: [vocab.len]bool = @splat(true);
    try testing.expectEqual(@as(usize, 1), try st.apply(testing.allocator, &mask));
    try testing.expectEqualSlices(bool, &.{ true, false, true, true, true, true }, &mask);
}

test "banned_strings: a phrase split into one token per character is stopped at its last character" {
    const vocab = [_]?[]const u8{ "敵", "を", "退", "け", "る", "の" };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    // The model wants 敵 を 退 け る; at け it must take its next choice.
    try simulate(&vocab, &.{"を退け"}, &.{ &.{0}, &.{1}, &.{2}, &.{ 3, 5 }, &.{4} }, &out);
    try testing.expectEqualStrings("敵を退のる", out.items);

    // Only け is turned off, and only right after を退.
    const idx = try Index.build(testing.allocator, &vocab, &.{"を退け"});
    var st: State = .{ .index = idx, .token_bytes = &vocab };
    defer st.deinit(testing.allocator);
    var mask: [vocab.len]bool = @splat(true);
    st.observe(&.{ 0, 1 });
    try testing.expectEqual(@as(usize, 0), try st.apply(testing.allocator, &mask));
    st.observe(&.{ 0, 1, 2 });
    try testing.expectEqual(@as(usize, 1), try st.apply(testing.allocator, &mask));
    try testing.expect(!mask[3]);
    try testing.expectEqual(@as(usize, 1), st.masked_tokens);
}

test "banned_strings: a verify row's mask is the one the serial draw builds after the row's tokens, the state stays" {
    const a = testing.allocator;
    const vocab = [_]?[]const u8{ "敵", "を", "退", "け", "る", "の", "を退け" };
    const idx = try Index.build(a, &vocab, &.{"を退け"});
    var st: State = .{ .index = idx, .token_bytes = &vocab };
    defer st.deinit(a);
    var off: std.ArrayList(u32) = .empty;
    defer off.deinit(a);
    st.observe(&.{0});
    // Rows of a chunk [を, 退, け]: row 0 after を, row 1 after を退 (け off), row 2 after を退け.
    var r = st.row();
    st.rowObserve(&r, 1);
    var m0: [vocab.len]bool = @splat(true);
    try testing.expectEqual(@as(usize, 1), try st.rowApply(a, &r, &m0, &off)); // the whole-phrase token only
    try testing.expect(m0[3] and !m0[6]);
    st.rowObserve(&r, 2);
    var m1: [vocab.len]bool = @splat(true);
    try testing.expectEqual(@as(usize, 2), try st.rowApply(a, &r, &m1, &off));
    try testing.expect(!m1[3] and !m1[6] and m1[4]);
    // The serial draw after the same tokens turns off the same ids; the row left the live state where it was.
    try testing.expectEqualStrings("敵", st.tailBytes());
    st.observe(&.{ 0, 1, 2 });
    var serial: [vocab.len]bool = @splat(true);
    _ = try st.apply(a, &serial);
    try testing.expectEqualSlices(bool, &m1, &serial);
    // A row with no token left keeps them all, as `undo` does.
    var only: [vocab.len]bool = @splat(false);
    only[3] = true;
    try testing.expectEqual(@as(usize, 0), try st.rowApply(a, &r, &only, &off));
    try testing.expect(only[3]);
}

test "banned_strings: a character whose UTF-8 bytes straddle two tokens is still stopped" {
    // 退 = E9 80 80. One token holds を and the lead byte, the next the two continuation bytes; け follows.
    const vocab = [_]?[]const u8{ "を\xe9", "\x80\x80", "け", "\x80\x80け", "x", "\xe9\x80" };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try simulate(&vocab, &.{"を退け"}, &.{ &.{0}, &.{ 3, 1 }, &.{ 2, 4 } }, &out);
    try testing.expectEqualStrings("を退x", out.items);

    const idx = try Index.build(testing.allocator, &vocab, &.{"を退け"});
    defer idx.release();
    // Set 2 for k = 4 (after "を\xe9") holds the tokens beginning "\x80\x80け": only id 3, not the bare "\x80\x80".
    try testing.expectEqualSlices(u32, &.{3}, idx.starts[0][4]);
    try testing.expectEqualSlices(u32, &.{}, idx.always);
}

test "banned_strings: a phrase followed by more text in the same token is never drawn" {
    const vocab = [_]?[]const u8{ "跳ねる", "跳", "ね", "る", "跳ね", "跳ぶ", "ねる" };
    const idx = try Index.build(testing.allocator, &vocab, &.{"跳ね"});
    var st: State = .{ .index = idx, .token_bytes = &vocab };
    defer st.deinit(testing.allocator);
    var mask: [vocab.len]bool = @splat(true);
    _ = try st.apply(testing.allocator, &mask);
    try testing.expectEqualSlices(bool, &.{ false, true, true, true, false, true, true }, &mask);
    // After 跳: ね and ねる would complete it; 跳ぶ and る would not.
    st.observe(&.{1});
    @memset(&mask, true);
    _ = try st.apply(testing.allocator, &mask);
    try testing.expectEqualSlices(bool, &.{ false, true, false, true, false, true, false }, &mask);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try simulate(&vocab, &.{"跳ね"}, &.{ &.{ 0, 4, 1 }, &.{ 6, 2, 3 } }, &out);
    try testing.expectEqualStrings("跳る", out.items);
}

test "banned_strings: two phrases, the thought is not masked, and the closer starts the content" {
    const vocab = [_]?[]const u8{ "を退け", "跳ね", "<think>", "</think>", "a", null };
    const idx = try Index.build(testing.allocator, &vocab, &.{ "を退け", "跳ね" });
    var st: State = .{ .index = idx, .token_bytes = &vocab, .opener_id = 2, .closer_id = 3, .in_think = true };
    defer st.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, idx.always);
    st.observe(&.{ 4, 0 });
    try testing.expect(!st.inContent());
    try testing.expectEqual(@as(usize, 0), st.tail_len);
    st.observe(&.{ 4, 0, 3, 4, 5 });
    try testing.expect(st.inContent());
    try testing.expectEqualStrings("a", st.tailBytes());
}

test "banned_strings: a protocol boundary skips the thought, undo turns the last draw's bans back on" {
    const vocab = [_]?[]const u8{ "を", "退", "け" };
    const idx = try Index.build(testing.allocator, &vocab, &.{"を退け"});
    var st: State = .{ .index = idx, .token_bytes = &vocab };
    defer st.deinit(testing.allocator);
    st.enterContentAt(2);
    st.observe(&.{ 0, 1, 0, 1 });
    try testing.expectEqualStrings("を退", st.tailBytes());
    var mask = [_]bool{ false, false, true };
    try testing.expectEqual(@as(usize, 1), try st.apply(testing.allocator, &mask));
    try testing.expect(!mask[2]);
    st.undo(&mask);
    try testing.expect(mask[2]);
    try testing.expectEqual(@as(u64, 1), st.fallbacks);
    try testing.expectEqual(@as(u64, 0), st.masked_tokens);
}

test "banned_strings: the tail keeps the last bytes across long tokens" {
    const long: []const u8 = &rep(80);
    const vocab = [_]?[]const u8{ long, "を退", "け" };
    const idx = try Index.build(testing.allocator, &vocab, &.{"を退け"});
    var st: State = .{ .index = idx, .token_bytes = &vocab };
    defer st.deinit(testing.allocator);
    st.observe(&.{ 1, 0 });
    try testing.expectEqual(@as(usize, max_word_bytes - 1), st.tail_len);
    st.observe(&.{ 1, 0, 1 });
    try testing.expect(std.mem.endsWith(u8, st.tailBytes(), "を退"));
    var mask: [3]bool = @splat(true);
    _ = try st.apply(testing.allocator, &mask);
    try testing.expect(!mask[2]);
}

test "banned_strings: check refuses what is not 1..64 phrases of 1..64 bytes" {
    const a = testing.allocator;
    const cases = [_]struct { body: []const u8, want: ?Fault }{
        .{ .body = "[\"を退け\",\"跳ね\"]", .want = null },
        .{ .body = "[]", .want = null },
        .{ .body = "null", .want = null },
        .{ .body = "\"を退け\"", .want = .not_array },
        .{ .body = "[\"a\",3]", .want = .not_string },
        .{ .body = "[\"\"]", .want = .bad_length },
        .{ .body = "[\"" ++ rep(65) ++ "\"]", .want = .bad_length },
        .{ .body = "[\"" ++ rep(64) ++ "\"]", .want = null },
    };
    for (cases) |c| {
        const p = try std.json.parseFromSlice(std.json.Value, a, c.body, .{});
        defer p.deinit();
        try testing.expectEqual(c.want, check(p.value));
    }
    var many: std.ArrayList(u8) = .empty;
    defer many.deinit(a);
    try many.append(a, '[');
    for (0..max_words + 1) |i| {
        if (i > 0) try many.append(a, ',');
        try many.appendSlice(a, "\"x\"");
    }
    try many.append(a, ']');
    const p = try std.json.parseFromSlice(std.json.Value, a, many.items, .{});
    defer p.deinit();
    try testing.expectEqual(@as(?Fault, .too_many), check(p.value));
}

test "banned_strings: the cache reuses an index for the same phrases and evicts the oldest" {
    const a = testing.allocator;
    const vocab = [_]?[]const u8{ "a", "b" };
    var cache: Cache = .{};
    defer cache.deinit();
    var hit = false;
    const first = try cache.get(a, &vocab, &.{"a"}, &hit);
    try testing.expect(!hit);
    const again = try cache.get(a, &vocab, &.{"a"}, &hit);
    try testing.expect(hit);
    try testing.expectEqual(first, again);
    again.release();
    // Five other lists push "a" out; the request still holding it keeps it alive.
    for ([_][]const u8{ "b", "c", "d", "e", "f" }) |w| (try cache.get(a, &vocab, &.{w}, &hit)).release();
    try testing.expectEqualSlices(u32, &.{0}, first.always);
    first.release();
    _ = (try cache.get(a, &vocab, &.{"a"}, &hit));
    try testing.expect(!hit);
    cache.entries[0].?.release();
}
