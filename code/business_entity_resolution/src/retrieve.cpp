// Country-scoped reverse blocking. The S1 index stays resident, targets stream
// in batches.
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using U = uint32_t;
const U BITS = 25, M = 1u << BITS;
U hashword(string_view v, U seed = 2166136261u) {
  for (unsigned char c : v)
    seed = (seed ^ c) * 16777619u;
  seed ^= seed >> 16;
  seed *= 0x7feb352du;
  seed ^= seed >> 15;
  return seed;
}
struct Record {
  string name, addr;
  U country;
};
const unordered_map<string, string> variants = {
    {"rd", "road"},       {"st", "street"},    {"str", "street"},
    {"ave", "avenue"},    {"av", "avenue"},    {"blvd", "boulevard"},
    {"dr", "drive"},      {"ln", "lane"},      {"ct", "court"},
    {"hwy", "highway"},   {"pkwy", "parkway"}, {"pl", "place"},
    {"apt", "apartment"}, {"ste", "suite"},    {"fl", "floor"},
    {"flr", "floor"},     {"nr", "near"},      {"opp", "opposite"},
    {"r", "rue"},         {"bd", "boulevard"}, {"imp", "impasse"},
    {"sq", "square"},     {"mt", "mount"},     {"n", "north"},
    {"s", "south"},       {"w", "west"},       {"e", "east"}};
const unordered_set<string> legal = {
    "llc",         "pvt", "limited",      "private", "ltd",  "corp",
    "corporation", "inc", "incorporated", "company", "co",   "plc",
    "llp",         "dba", "sarl",         "sas",     "sasu", "sa",
    "sci",         "the", "and",          "ltds",    "prvt"};
string clean(string_view raw, bool addr) {
  string word, out, backup;
  auto flush = [&]() {
    if (word.empty())
      return;
    if (addr) {
      auto it = variants.find(word);
      if (it != variants.end())
        word = it->second;
    } else if (legal.count(word)) {
      backup = word;
      word.clear();
      return;
    }
    if (!out.empty())
      out += ' ';
    out += word;
    word.clear();
  };
  for (size_t j = 0; j < raw.size(); j++) {
    unsigned char c = raw[j];
    if (c >= 128) {
      if (c == 195 && j + 1 < raw.size()) {
        unsigned char t = raw[++j];
        t = (t & 31);
        char ch = 'a';
        if (t == 7)
          ch = 'c';
        else if (t >= 8 && t <= 11)
          ch = 'e';
        else if (t >= 12 && t <= 15)
          ch = 'i';
        else if (t == 17)
          ch = 'n';
        else if (t >= 18 && t <= 24)
          ch = 'o';
        else if (t >= 25 && t <= 28)
          ch = 'u';
        else if (t >= 29)
          ch = 'y';
        word += ch;
      } else
        word += c;
    } else if (isalnum(c))
      word += char(tolower(c));
    else if (c != '\'' && c != '.')
      flush();
  }
  flush();
  return out.empty() ? backup : out;
}
Record parse(const string &line) {
  auto a = line.find('\t'), b = line.find('\t', a + 1),
       c = line.find('\t', b + 1);
  if (a == string::npos || b == string::npos || c == string::npos ||
      line.find('\t', c + 1) != string::npos)
    throw runtime_error("Invalid TSV record");
  string_view v(line);
  return {clean(v.substr(a + 1, b - a - 1), false),
          clean(v.substr(b + 1, c - b - 1), true), hashword(v.substr(c + 1))};
}
vector<string_view> words(string_view s) {
  vector<string_view> v;
  v.reserve(12);
  for (size_t i = 0; i < s.size();) {
    auto j = s.find(' ', i);
    v.push_back(s.substr(i, j - i));
    if (j == string::npos)
      break;
    i = j + 1;
  }
  return v;
}
string compact(const string &s) {
  string x;
  x.reserve(s.size());
  for (char c : s)
    if (c != ' ')
      x += c;
  return x;
}
// Store key class in the high bits and a hashed posting slot in the low bits.
void keys(const Record &r, vector<U> &out) {
  out.clear();
  auto add = [&](U x, U k) {
    U y = (x ^ r.country ^ (0x9e3779b9u * (k + 1))) * 2654435761u;
    out.push_back((k << BITS) | (y >> (32 - BITS)));
  };
  string n = compact(r.name), a = compact(r.addr);
  if (!n.empty())
    add(hashword(n), 0);
  if (!a.empty())
    add(hashword(a), 1);
  auto nw = words(r.name), aw = words(r.addr);
  for (auto w : nw)
    if (w.size() > 1)
      add(hashword(w), 2);
  for (auto w : aw)
    if (w.size() > 2)
      add(hashword(w), 3);
  // Contiguous character shingles survive local edits and missing word breaks.
  for (size_t i = 0; i + 5 <= n.size(); i++)
    add(hashword(string_view(n).substr(i, 5)), 4);
  for (size_t i = 0; i + 7 <= a.size(); i += 1)
    add(hashword(string_view(a).substr(i, 7)), 5);
  for (size_t i = 0; i < min(nw.size(), size_t(4)); i++) {
    U h = hashword(nw[i]);
    for (size_t j = 0; j < min(aw.size(), size_t(10)); j++) {
      auto w = aw[j];
      if (w.size() < 3 && !isdigit((unsigned char)w[0]))
        continue;
      if (j < 2 || j + 3 >= aw.size() || isdigit((unsigned char)w[0]))
        add(hashword(w, h), 6);
    }
    for (size_t j = 0; j < i; j++)
      add(h ^ hashword(nw[j]), 7);
  }
  sort(out.begin(), out.end());
  out.erase(unique(out.begin(), out.end()), out.end());
}
struct Index {
  vector<Record> refs;
  vector<U> offsets, postings;
  void build() {
    offsets.assign(M + 1, 0);
    vector<U> k;
    for (auto &r : refs) {
      keys(r, k);
      for (U v : k)
        offsets[(v & (M - 1)) + 1]++;
    }
    partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    postings.resize(offsets.back());
    auto cursor = offsets;
    for (U i = 0; i < refs.size(); i++) {
      keys(refs[i], k);
      for (U v : k)
        postings[cursor[v & (M - 1)]++] = i;
    }
  }
};
struct Hit {
  U id = UINT_MAX;
  int score = 0;
};
struct Scratch {
  vector<U> slots, touched;
  vector<int> sums;
  Scratch(size_t n) : sums(n) {}
  array<Hit, 3> query(const Record &r, const Index &idx) {
    static const int cap[] = {3000, 1500, 700, 160, 180, 100, 400, 1200};
    static const int boost[] = {75, 65, 14, 7, 5, 3, 11, 42};
    keys(r, slots);
    touched.clear();
    for (U key : slots) {
      U kind = key >> BITS, slot = key & (M - 1);
      U start = idx.offsets[slot], end = idx.offsets[slot + 1],
        freq = end - start;
      if (!freq || freq > U(cap[kind]))
        continue;
      int weight = boost[kind] * (12 - (31 - __builtin_clz(freq)));
      for (U p = start; p < end; p++) {
        U i = idx.postings[p];
        if (!sums[i])
          touched.push_back(i);
        sums[i] += weight;
      }
    }
    array<Hit, 3> top{};
    for (U i : touched) {
      int v = sums[i];
      sums[i] = 0;
      if (v < top.back().score || idx.refs[i].country != r.country)
        continue;
      Hit h{i, v};
      for (auto &b : top)
        if (h.score > b.score || (h.score == b.score && h.id < b.id))
          swap(b, h);
    }
    return top;
  }
};
float fraction(int x, int y) { return y ? float(x) / y : 0; }
float lcs(string_view a, string_view b) {
  // Bit-parallel longest common subsequence on at most 64 query bytes.
  if (a.size() > b.size())
    swap(a, b);
  if (a.empty())
    return 0;
  a = a.substr(0, 64);
  b = b.substr(0, 96);
  uint64_t masks[256] = {}, state = 0;
  for (size_t i = 0; i < a.size(); i++)
    masks[(unsigned char)a[i]] |= uint64_t(1) << i;
  for (unsigned char c : b) {
    uint64_t x = state | masks[c];
    state = x & ~(x - ((state << 1) | 1));
  }
  return fraction(2 * __builtin_popcountll(state), a.size() + b.size());
}
struct Pair {
  U ref, target;
  uint8_t f[32];
};
static_assert(sizeof(Pair) == 40);
void compare(const string &x, const string &y, uint8_t *p) {
  auto a = words(x), b = words(y);
  int shared = 0, nd = 0, md = 0, nums = 0, chars = 0, common = 0;
  string_view first1, first2;
  for (auto w : b)
    if (isdigit((unsigned char)w.front())) {
      if (!md)
        first2 = w;
      md++;
    }
  for (auto w : a) {
    bool number = isdigit((unsigned char)w.front());
    if (number) {
      if (!nd)
        first1 = w;
      nd++;
    }
    auto it = find(b.begin(), b.end(), w);
    if (it != b.end()) {
      shared++;
      nums += number;
      chars += w.size();
      common = max(common, int(w.size()));
      *it = {};
    }
  }
  string s = compact(x), t = compact(y);
  int lo = min(s.size(), t.size()), hi = max(s.size(), t.size());
  float vals[] = {float(!x.empty() && x == y),
                  lcs(s, t),
                  fraction(lo, hi),
                  fraction(shared, a.size() + b.size() - shared),
                  fraction(shared, a.size()),
                  fraction(shared, b.size()),
                  fraction(chars, lo),
                  fraction(chars, hi),
                  fraction(common, lo),
                  float(lo && s.front() == t.front()),
                  float(lo && s.back() == t.back()),
                  float(!first1.empty() && first1 == first2),
                  fraction(nums, max(nd, md)),
                  float(nd && md && !nums)};
  for (int i = 0; i < 14; i++)
    p[i] = uint8_t(vals[i] * 200 + .5f);
}
Pair features(const Record &a, const Record &b, U i, U j, int score, int other,
              int rank) {
  Pair pair{i, j, {}};
  compare(a.name, b.name, pair.f);
  compare(a.addr, b.addr, pair.f + 14);
  pair.f[28] = min(255, int(log1p(score) * 23));
  pair.f[29] = int(200 * fraction(score, score + other));
  pair.f[30] = rank;
  pair.f[31] = min(size_t(250), a.name.size() + b.name.size());
  return pair;
}
int main(int argc, char **argv) {
  if (argc != 5) {
    cerr << "retrieve source1 source2 source3 prefix\n";
    return 1;
  }
  ios::sync_with_stdio(false);
  string prefix = argv[4];
  Index idx;
  ifstream ref(argv[1]);
  string line;
  ofstream ids(prefix + ".ref"), targets(prefix + ".target"),
      pairs(prefix + ".bin", ios::binary);
  if (!ref || !ids || !targets || !pairs)
    return 2;
  getline(ref, line);
  while (getline(ref, line)) {
    if (line.empty())
      continue;
    if (line.back() == '\r')
      line.pop_back();
    ids << line.substr(0, line.find('\t')) << '\n';
    idx.refs.push_back(parse(line));
  }
  if (idx.refs.empty())
    return 3;
  idx.build();
  cerr << prefix << " index " << idx.refs.size() << " postings "
       << idx.postings.size() << endl;
  vector<Scratch> buffers;
  for (int i = 0; i < omp_get_max_threads(); i++)
    buffers.emplace_back(idx.refs.size());
  U j = 0;
  long long count = 0;
  for (int src : {2, 3}) {
    ifstream in(argv[src]);
    if (!in)
      return 4;
    getline(in, line);
    while (in) {
      vector<string> batch;
      batch.reserve(32768);
      while (batch.size() < 32768 && getline(in, line)) {
        if (line.empty())
          continue;
        if (line.back() == '\r')
          line.pop_back();
        targets << line.substr(0, line.find('\t')) << '\n';
        batch.push_back(line);
      }
      vector<array<Pair, 3>> result(batch.size());
      vector<int> sizes(batch.size());
#pragma omp parallel for schedule(dynamic, 256)
      for (int k = 0; k < (int)batch.size(); k++) {
        auto b = parse(batch[k]);
        auto top = buffers[omp_get_thread_num()].query(b, idx);
        for (int h = 0; h < 3 && top[h].score; h++) {
          if (h > 0 && top[h].score * 7 < top[0].score)
            break;
          auto a = top[h];
          result[k][h] = features(idx.refs[a.id], b, a.id, j + k, a.score,
                                  top[h == 0 ? 1 : 0].score, h);
          sizes[k]++;
        }
      }
      for (size_t k = 0; k < batch.size(); k++) {
        pairs.write((char *)result[k].data(), sizes[k] * sizeof(Pair));
        count += sizes[k];
      }
      j += batch.size();
      if (j % 524288 < 32768)
        cerr << prefix << " processed " << j << " pairs " << count << endl;
    }
  }
  pairs.close();
  ids.close();
  targets.close();
  if (!pairs || !ids || !targets)
    return 5;
  cerr << prefix << " finished " << j << " candidates " << count << endl;
}
