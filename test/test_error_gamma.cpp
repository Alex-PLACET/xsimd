/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 * Copyright (c) QuantStack                                                 *
 * Copyright (c) Serge Guelton                                              *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include "xsimd/xsimd.hpp"
#ifndef XSIMD_NO_SUPPORTED_ARCHITECTURE

#include "test_utils.hpp"

template <class B>
struct error_gamma_test
{
    using batch_type = B;
    using value_type = typename B::value_type;
    static constexpr size_t size = B::size;
    using vector_type = std::vector<value_type>;

    size_t nb_input;
    vector_type input;
    vector_type gamma_input;
    vector_type gamma_neg_input;
    vector_type expected;

    error_gamma_test()
    {
        nb_input = size * 10000;
        input.resize(nb_input);
        gamma_input.resize(nb_input);
        gamma_neg_input.resize(nb_input);
        for (size_t i = 0; i < nb_input; ++i)
        {
            input[i] = value_type(-1.5) + i * value_type(3) / nb_input;
            gamma_input[i] = value_type(0.5) + i * value_type(3) / nb_input;
            gamma_neg_input[i] = value_type(-3.99) + i * value_type(0.9) / nb_input;
        }
        expected.resize(nb_input);
    }

    void test_error_functions()
    {
        // erf
        {
            std::transform(input.cbegin(), input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::erf(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, input, i);
                out = erf(in);
                detail::load_batch(ref, expected, i);
                INFO("erf");
                CHECK_BATCH_EQ(ref, out);
            }
        }
        // erfc
        {
            std::transform(input.cbegin(), input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::erfc(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, input, i);
                out = erfc(in);
                detail::load_batch(ref, expected, i);
                INFO("erfc");
                CHECK_BATCH_EQ(ref, out);
            }
        }
    }

    void test_gamma_functions()
    {
        // tgamma
        {
            std::transform(gamma_input.cbegin(), gamma_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::tgamma(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, gamma_input, i);
                out = tgamma(in);
                detail::load_batch(ref, expected, i);
                INFO("tgamma");
                CHECK_BATCH_EQ(ref, out);
            }
        }
        // tgamma (negative input)
        {
            std::transform(gamma_neg_input.cbegin(), gamma_neg_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::tgamma(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, gamma_neg_input, i);
                out = tgamma(in);
                detail::load_batch(ref, expected, i);
                INFO("tgamma (negative input)");
                CHECK_BATCH_EQ(ref, out);
            }
        }
        // lgamma
        {
            std::transform(gamma_input.cbegin(), gamma_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::lgamma(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, gamma_input, i);
                out = lgamma(in);
                detail::load_batch(ref, expected, i);
                INFO("lgamma");
                CHECK_BATCH_EQ(ref, out);
            }
        }
#if !(XSIMD_WITH_AVX && !XSIMD_WITH_AVX2)

        // tgamma (negative input)
        {
            std::transform(gamma_neg_input.cbegin(), gamma_neg_input.cend(), expected.begin(),
                           [](const value_type& v)
                           { return std::lgamma(v); });
            for (size_t i = 0; i < nb_input; i += size)
            {
                batch_type in, out, ref;
                detail::load_batch(in, gamma_neg_input, i);
                out = lgamma(in);
                detail::load_batch(ref, expected, i);
                INFO("lgamma (negative input)");
                CHECK_BATCH_EQ(ref, out);
            }
        }
#endif
    }
};

TEST_CASE_TEMPLATE("[error gamma]", B, BATCH_FLOAT_TYPES)
{
    error_gamma_test<B> Test;

    SUBCASE("error")
    {
        Test.test_error_functions();
    }

    // overflowing lanes used to step down to 3 one at a time, forever for large ones
    SUBCASE("tgamma overflow")
    {
        using value_type = typename B::value_type;
        const value_type inf = std::numeric_limits<value_type>::infinity();
        for (value_type big : { value_type(200), value_type(1e9), std::numeric_limits<value_type>::max(), inf })
        {
            INFO("lane " << big);
            std::array<value_type, B::size> in, out;
            in.fill(value_type(5));
            in[0] = big;
            xsimd::tgamma(B::load_unaligned(in.data())).store_unaligned(out.data());
            // returning at all shows the recurrence terminated: there is no inf
            // with fast-math
#ifndef __FAST_MATH__
            CHECK(out[0] == inf);
#endif
            for (size_t i = 1; i < B::size; ++i)
                CHECK(out[i] == doctest::Approx(value_type(24)));
        }
    }

    // the double kernel is accurate to about half an ulp on positive arguments
    SUBCASE("tgamma accuracy")
    {
        using value_type = typename B::value_type;
        if (std::is_same<value_type, double>::value)
        {
            const value_type inputs[] = { 1, 2, 3, 5, 10, 18, 23, 0.5, -0.5, -1.5, 1e-300, -1e-300, 7.999999999999, 8, 8.5, 33.25, -33.25, 100.125, -100.125, 170.9, -170.9, -177.5 };
            for (value_type v : inputs)
            {
                INFO("tgamma(" << v << ")");
                const value_type ref = static_cast<value_type>(std::tgamma(static_cast<long double>(v)));
                std::array<value_type, B::size> out;
                xsimd::tgamma(B(v)).store_unaligned(out.data());
                // only x87 long double is a trustworthy reference: elsewhere it may
                // be no wider than double, or wider with a double precision tgammal
                const value_type ulp = std::nextafter(std::fabs(ref), std::numeric_limits<value_type>::infinity()) - std::fabs(ref);
                const value_type slack = std::numeric_limits<long double>::digits == 64 ? 1 : 8;
                CHECK(std::fabs(out[0] - ref) <= slack * ulp);
            }
        }
    }

    // below the underflow limit the sign still alternates between poles
    SUBCASE("tgamma large negative")
    {
        using value_type = typename B::value_type;
        for (value_type v : { value_type(-200.5), value_type(-201.5), value_type(-1000.25) })
        {
            INFO("tgamma(" << v << ")");
            std::array<value_type, B::size> out;
            xsimd::tgamma(B(v)).store_unaligned(out.data());
            if (std::is_same<value_type, double>::value)
            {
                CHECK(out[0] == 0);
                CHECK(std::signbit(out[0]) == std::signbit(std::tgamma(v)));
            }
        }
    }

    SUBCASE("gamma")
    {
        Test.test_gamma_functions();
    }
}
#endif
