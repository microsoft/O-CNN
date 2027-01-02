#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <octree_nn.h>
#include <octree_samples.h>
#include <merge_octrees.h>
#include <types.h>


TEST(VecResizeTest, TestVecResize) {
  vector<int> vec0{ 3 }, gt0{ 3, 3, 3 };
  resize_with_last_val(vec0, 3);
  ASSERT_EQ(vec0, gt0);

  vector<int> vec1{ 3, 1, 1, 3 }, gt1{3, 1, 1};
  resize_with_last_val(vec1, 3);
  ASSERT_EQ(vec1, gt1);

  vector<int> vec2, gt2;
  resize_with_last_val(vec2, 3);
  ASSERT_EQ(vec2, gt2);
}

TEST(BiliearNeigh, TestBiliearNeigh) {
  const char* octree1 = (const char*) octree::get_one_octree("octree_1");
  vector<char> buffer;
  merge_octrees(buffer, vector<const char*> {octree1});

  OctreeParser parser;
  parser.set_cpu(buffer.data());

  int depth = 4;
  vector<int> bidx(parser.info().node_num(depth + 1) * 8);
  const int* child0 = parser.children_cpu(depth);
  const int nnum0 = parser.info().node_num(depth);
  const int nnum1 = parser.info().node_num(depth + 1);
  bilinear_neigh_cpu(bidx.data(), parser.neighbor_cpu(depth),
      child0, nnum0, NeighHelper::get_bilinear_array().data());

  // check
  typedef typename KeyTrait<uintk>::uints uints;
  const int weights[8] = { 27, 9, 9, 9, 3, 3, 3, 1 };
  const uintk* key0 = parser.key_cpu(depth);
  const uintk* key1 = parser.key_cpu(depth + 1);
  ASSERT_TRUE(parser.info().is_key2xyz());
  auto key_to_xyz = [](float * xyz, const uintk * key) {
    const uints* ptr = (const uints*)key;
    for (int i = 0; i < 3; ++i) { xyz[i] = (float)ptr[i] + 0.5f; }
  };
  for (int i = 0; i < nnum1; ++i) {
    float xyz0[3], xyz1[3];
    key_to_xyz(xyz1, key1 + i);
    for (int c = 0; c < 3; ++c) {
      xyz1[c] /= 2.0f;
    }

    for (int k = 0; k < 8; ++k) {
      int j = bidx[i * 8 + k];
      if (j < 0) continue;
      key_to_xyz(xyz0, key0 + j);

      int weight = 1;
      for (int c = 0; c < 3; ++c) {
        float dis = fabsf(xyz0[c] - xyz1[c]);
        ASSERT_LT(dis, 1.0f);
        weight *= (int)((1 - dis) * 4);
      }
      ASSERT_EQ(weight, weights[k]);
    }
  }

  // check
  vector<uintk> xyz10(nnum1 * 8), key10(nnum1 * 8), key_octree(nnum0);
  vector<float> fracs(nnum1 * 3);
  bilinear_xyz_cpu(xyz10.data(), fracs.data(), depth,
      parser.key_cpu(depth + 1), depth + 1, nnum1);
  xyz2key_cpu(key10.data(), xyz10.data(), xyz10.size(), depth);
  xyz2key_cpu(key_octree.data(), key0, nnum0, depth);
  vector<int> sidx(nnum1 * 8);
  search_key_cpu(sidx.data(), key_octree.data(), key_octree.size(),
      key10.data(), key10.size());
  for (int i = 0; i < sidx.size(); ++i) {
    ASSERT_EQ(sidx[i], bidx[i]);
  }
}

TEST(Coord2xyzTest, TestCoord2xyz) {
  typedef typename KeyTrait<uintk>::uints uints;

  float coord[] = {1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8 };
  uints xyz[] = { 1, 3, 5, 7, 2, 4, 6, 8 };
  uintk rst[2] = { 0 };
  coord2xyz_cpu(rst, coord, 2, 4);
  uints* ptr = (uints*)rst;
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(ptr[i], xyz[i]);
  }
}

TEST(MortonKeyTest, TestComputeKeyAndPtAllDepths) {
  const int max_depth = (sizeof(uintk) == 4) ? 10 : 21;
  auto ref_encode = [](const uintk* pt, int depth) -> uintk {
    uintk key = 0;
    const int lim = depth < 0 ? 0 : (depth > max_depth ? max_depth : depth);
    for (int i = 0; i < lim; ++i) {
      uintk mask = uintk(1) << i;
      key |= ((pt[0] & mask) << (2 * i + 2)) |
             ((pt[1] & mask) << (2 * i + 1)) |
             ((pt[2] & mask) << (2 * i));
    }
    return key;
  };
  auto ref_decode = [](uintk* pt, uintk key, int depth) {
    pt[0] = pt[1] = pt[2] = 0;
    const int lim = depth < 0 ? 0 : (depth > max_depth ? max_depth : depth);
    for (int i = 0; i < lim; ++i) {
      pt[0] |= ((key >> (3 * i + 2)) & uintk(1)) << i;
      pt[1] |= ((key >> (3 * i + 1)) & uintk(1)) << i;
      pt[2] |= ((key >> (3 * i + 0)) & uintk(1)) << i;
    }
  };

  for (int d = 0; d <= max_depth; ++d) {
    // Test all single-bit positions and boundary/all-ones patterns
    for (int b = 0; b <= max_depth; ++b) {
      uintk v = (b == max_depth) ? ~uintk(0) : (uintk(1) << b);
      uintk cases[4][3] = {
        { v, 0, 0 },
        { 0, v, 0 },
        { 0, 0, v },
        { v, v ^ uintk(0x55555), v ^ uintk(0xaaaaa) },
      };
      for (int c = 0; c < 4; ++c) {
        uintk got_k = 0;
        compute_key(got_k, cases[c], d);
        uintk exp_k = ref_encode(cases[c], d);
        ASSERT_EQ(got_k, exp_k) << "d=" << d << " b=" << b << " c=" << c;

        uintk got_pt[3] = { 99, 99, 99 }, exp_pt[3] = { 0, 0, 0 };
        uintk test_key = got_k | (~uintk(0) << (3 * d < static_cast<int>(sizeof(uintk) * 8) ? 3 * d : 0));
        if (d == 0) test_key = ~uintk(0);
        compute_pt(got_pt, test_key, d);
        ref_decode(exp_pt, test_key, d);
        ASSERT_EQ(got_pt[0], exp_pt[0]) << "d=" << d << " b=" << b;
        ASSERT_EQ(got_pt[1], exp_pt[1]) << "d=" << d << " b=" << b;
        ASSERT_EQ(got_pt[2], exp_pt[2]) << "d=" << d << " b=" << b;
      }
    }
  }
}

TEST(MortonKeyTest, TestXyz2KeyAndKey2XyzCpu) {
  typedef typename KeyTrait<uintk>::uints uints;
  const int lane_bits = static_cast<int>(sizeof(uints) * 8);
  const int max_depth = lane_bits;  // 8 for uint32, 16 for uint64
  const int num = 64;

  for (int d = 0; d <= max_depth; ++d) {
    vector<uintk> xyz(num), key(num), back(num);
    for (int i = 0; i < num; ++i) {
      uints lanes[4];
      lanes[0] = static_cast<uints>((i * 29 + 1) & ((1u << lane_bits) - 1u));
      lanes[1] = static_cast<uints>((i * 53 + 7) & ((1u << lane_bits) - 1u));
      lanes[2] = static_cast<uints>((i * 97 + 13) & ((1u << lane_bits) - 1u));
      lanes[3] = static_cast<uints>((i * 11 + 3) & ((1u << lane_bits) - 1u));
      memcpy(&xyz[i], lanes, sizeof(uintk));
    }
    xyz2key_cpu(key.data(), xyz.data(), num, d);
    key2xyz_cpu(back.data(), key.data(), num, d);

    const uintk coord_mask = (d == 0) ? uintk(0) :
        ((d == lane_bits) ? ((uintk(1) << lane_bits) - uintk(1)) : ((uintk(1) << d) - uintk(1)));
    for (int i = 0; i < num; ++i) {
      uints in_l[4], key_l[4], back_l[4];
      memcpy(in_l, &xyz[i], sizeof(uintk));
      memcpy(key_l, &key[i], sizeof(uintk));
      memcpy(back_l, &back[i], sizeof(uintk));

      // Verify batch id lane is preserved in both directions
      ASSERT_EQ(key_l[3], in_l[3]) << "d=" << d << " i=" << i;
      ASSERT_EQ(back_l[3], in_l[3]) << "d=" << d << " i=" << i;
      // Verify masked coordinates round-trip exactly
      ASSERT_EQ(static_cast<uintk>(back_l[0]), static_cast<uintk>(in_l[0]) & coord_mask);
      ASSERT_EQ(static_cast<uintk>(back_l[1]), static_cast<uintk>(in_l[1]) & coord_mask);
      ASSERT_EQ(static_cast<uintk>(back_l[2]), static_cast<uintk>(in_l[2]) & coord_mask);

      // Verify key matches compute_key on the unpacked lanes
      uintk pt[3] = { in_l[0], in_l[1], in_l[2] }, exp_k = 0;
      compute_key(exp_k, pt, d);
      uints exp_l[4];
      memcpy(exp_l, &exp_k, sizeof(uintk));
      exp_l[3] = in_l[3];
      memcpy(&exp_k, exp_l, sizeof(uintk));
      ASSERT_EQ(key[i], exp_k) << "d=" << d << " i=" << i;
    }
  }
}