// Join training labels and materialize the exact model input and decision sets.
#include <bits/stdc++.h>
using namespace std;
using U = uint32_t;
struct Pair {
  U ref, target;
  uint8_t features[32];
};
void check(bool ok, const string &what) {
  if (!ok)
    throw runtime_error(what);
}
vector<string> read_ids(string path, string prefix) {
  ifstream f(path);
  check(f.good(), path);
  vector<string> ids;
  string id;
  while (getline(f, id)) {
    check(id.rfind(prefix, 0) == 0 &&
              id.find_first_of(",\t\r ") == string::npos,
          "Malformed ID");
    ids.push_back(id);
  }
  return ids;
}
void labels(string base, string gt) {
  auto rows = read_ids(base + ".ref", "S1-");
  unordered_map<string, U> pos;
  for (U i = 0; i < rows.size(); i++)
    check(pos.emplace(rows[i], i).second, "Repeated reference");
  vector<U> n(rows.size(), UINT_MAX);
  unordered_map<string, U> owner;
  owner.reserve(4 * rows.size());
  string line;
  ifstream gold(gt);
  check(bool(getline(gold, line)), "Missing truth");
  while (getline(gold, line)) {
    if (line.empty())
      continue;
    if (line.back() == '\r')
      line.pop_back();
    auto t = line.find('\t');
    check(t != string::npos, "Need tab in ground truth");
    U i = pos.at(line.substr(0, t));
    check(n[i] == UINT_MAX, "Duplicate label");
    n[i] = 0;
    istringstream stream(line.substr(t + 1));
    string token;
    while (getline(stream, token, ',')) {
      if (token.empty())
        continue;
      check(owner.emplace(token, i).second, "Repeated target in truth");
      n[i]++;
    }
  }
  check(find(n.begin(), n.end(), UINT_MAX) == n.end(), "Missing labels");
  ofstream counts(base + ".count", ios::binary),
      owners(base + ".owner", ios::binary);
  counts.write((char *)n.data(), n.size() * sizeof(U));
  ifstream targets(base + ".target");
  size_t links = 0;
  while (getline(targets, line)) {
    auto it = owner.find(line);
    U value = it == owner.end() ? UINT_MAX : it->second;
    if (value != UINT_MAX)
      links++;
    owners.write((char *)&value, sizeof(U));
  }
  check(links == owner.size() && counts && owners,
        "Training labels and targets disagree");
}
void output(string base, string folder) {
  auto refs = read_ids(base + ".ref", "S1-"),
       targets = read_ids(base + ".target", "S");
  for (auto &t : targets)
    check(t.rfind("S2-", 0) == 0 || t.rfind("S3-", 0) == 0, "Not S2/S3");
  {
    unordered_set<string> unique(refs.begin(), refs.end());
    check(unique.size() == refs.size(), "Duplicate S1");
  }
  {
    unordered_set<string> unique(targets.begin(), targets.end());
    check(unique.size() == targets.size(), "Duplicate target");
  }
  vector<U> offset(refs.size() + 1);
  ifstream pairs(base + ".bin", ios::binary), keep(base + ".keep", ios::binary);
  check(bool(pairs && keep), "Missing inference files");
  Pair p;
  while (pairs.read((char *)&p, sizeof p))
    offset.at(p.ref + 1)++;
  partial_sum(offset.begin(), offset.end(), offset.begin());
  vector<U> ids(offset.back());
  vector<char> flags(ids.size());
  auto cursor = offset;
  pairs.clear();
  pairs.seekg(0);
  while (pairs.read((char *)&p, sizeof p)) {
    U loc = cursor[p.ref]++;
    ids[loc] = p.target;
    check(bool(keep.get(flags[loc])), "Too few decisions");
  }
  check(keep.peek() == EOF, "Extra decisions");
  ofstream cand(folder + "/candidate_pairs.tsv"),
      fin(folder + "/matching_results.tsv");
  cand << "source1_entity_id\tcandidate_entity_ids\n";
  fin << "source1_entity_id\tmatched_entity_ids\n";
  size_t matches = 0, singletons = 0;
  for (U i = 0; i < refs.size(); i++) {
    cand << refs[i] << '\t';
    fin << refs[i] << '\t';
    bool first = true;
    for (U p = offset[i]; p < offset[i + 1]; p++) {
      if (p != offset[i]) {
        check(ids[p] > ids[p - 1], "Duplicate or unordered pair");
        cand << ',';
      }
      auto &id = targets.at(ids[p]);
      cand << id;
      if (flags[p]) {
        if (!first)
          fin << ',';
        fin << id;
        first = false;
        matches++;
      }
    }
    if (first)
      singletons++;
    cand << '\n';
    fin << '\n';
  }
  cand.close();
  fin.close();
  check(bool(cand && fin), "Output write failed");
  cout << refs.size() << " " << targets.size() << " " << ids.size() << " "
       << matches << " " << singletons << endl;
}
int main(int argc, char **argv) {
  ios::sync_with_stdio(false);
  check(argc == 4, "assemble labels|output prefix path");
  if (string(argv[1]) == "labels")
    labels(argv[2], argv[3]);
  else if (string(argv[1]) == "output")
    output(argv[2], argv[3]);
  else
    return 1;
}
