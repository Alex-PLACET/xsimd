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

#ifndef XSIMD_COMMON_MATH_HPP
#define XSIMD_COMMON_MATH_HPP

#include "../xsimd_scalar.hpp"
#include "./xsimd_common_details.hpp"
#include "./xsimd_common_trigo.hpp"

#include <type_traits>

namespace xsimd
{

    namespace kernel
    {

        using namespace types;
        // abs
        template <class A, class T, class>
        XSIMD_INLINE batch<T, A> abs(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            if (std::is_unsigned_v<T>)
                return self;
            else
            {
                auto sign = bitofsign(self);
                auto inv = self ^ sign;
                return inv - sign;
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> abs(batch<std::complex<T>, A> const& z, requires_arch<common>) noexcept
        {
            return hypot(z.real(), z.imag());
        }

        // avg
        template <class A, class T>
        XSIMD_INLINE batch<T, A> avg(batch<T, A> const& x, batch<T, A> const& y, requires_arch<common>) noexcept
        {
            if constexpr (std::is_integral_v<T>)
            {
                if constexpr (std::is_signed_v<T>)
                {
                    // Inspired by
                    // https://stackoverflow.com/questions/5697500/take-the-average-of-two-signed-numbers-in-c
                    auto t = (x & y) + ((x ^ y) >> 1);
                    auto t_u = bitwise_cast<std::make_unsigned_t<T>>(t);
                    return t + (bitwise_cast<T>(t_u >> (8 * sizeof(T) - 1)) & (x ^ y));
                }
                else
                {
                    return (x & y) + ((x ^ y) >> 1);
                }
            }
            else
            {
                return (x + y) / 2;
            }
        }

        // avgr
        template <class A, class T>
        XSIMD_INLINE batch<T, A> avgr(batch<T, A> const& x, batch<T, A> const& y, requires_arch<common>) noexcept
        {
            if constexpr (std::is_integral_v<T>)
            {
                constexpr unsigned shift = 8 * sizeof(T) - 1;
                auto adj = std::is_signed_v<T> ? ((x ^ y) & 0x1) : (((x ^ y) << shift) >> shift);
                return ::xsimd::kernel::avg(x, y, A {}) + adj;
            }
            else
            {
                return ::xsimd::kernel::avg(x, y, A {});
            }
        }

        // batch_cast
        template <class A, class T>
        XSIMD_INLINE batch<T, A> batch_cast(batch<T, A> const& self, batch<T, A> const&, requires_arch<common>) noexcept
        {
            return self;
        }

        namespace detail
        {
            template <class A, class T_out, class T_in>
            XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const& out, requires_arch<common>, with_fast_conversion) noexcept
            {
                return fast_cast(self, out, A {});
            }
#if defined(__clang__) || __GNUC__
            template <class A, class T_out, class T_in>
            XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const&, requires_arch<common>, with_slow_conversion) noexcept
                __attribute__((no_sanitize("undefined")));
#endif
            template <class A, class T_out, class T_in>
            XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const&, requires_arch<common>, with_slow_conversion) noexcept
            {
                static_assert(!std::is_same_v<T_in, T_out>, "there should be no conversion for this type combination");
                using batch_type_in = batch<T_in, A>;
                using batch_type_out = batch<T_out, A>;
                static_assert(batch_type_in::size == batch_type_out::size, "compatible sizes");
                alignas(A::alignment()) T_in buffer_in[batch_type_in::size];
                alignas(A::alignment()) T_out buffer_out[batch_type_out::size];
                self.store_aligned(&buffer_in[0]);
                for (size_t i = 0; i < batch_type_in::size; ++i)
                    buffer_out[i] = static_cast<T_out>(buffer_in[i]);
                return batch_type_out::load_aligned(buffer_out);
            }

        }

        template <class A, class T_out, class T_in>
        XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const& out, requires_arch<common>) noexcept
        {
            return detail::batch_cast(self, out, A {}, detail::conversion_type<A, T_in, T_out> {});
        }

        // bitofsign
        template <class A, class T>
        XSIMD_INLINE batch<T, A> bitofsign(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            static_assert(std::is_integral_v<T>, "int type implementation");
            if (std::is_unsigned_v<T>)
                return batch<T, A>(0);
            else
                return self >> (T)(8 * sizeof(T) - 1);
        }

        template <class A>
        XSIMD_INLINE batch<float, A> bitofsign(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return self & constants::signmask<batch<float, A>>();
        }
        template <class A>
        XSIMD_INLINE batch<double, A> bitofsign(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return self & constants::signmask<batch<double, A>>();
        }

        // bitwise_cast
        template <class A, class T>
        XSIMD_INLINE batch<T, A> bitwise_cast(batch<T, A> const& self, batch<T, A> const&, requires_arch<common>) noexcept
        {
            return self;
        }

        // cbrt
        /* origin: boost/simd/arch/common/simd/function/cbrt.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> cbrt(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            batch_type z = abs(self);
#ifndef XSIMD_NO_DENORMALS
            auto denormal = z < constants::smallestposval<batch_type>();
            z = select(denormal, z * constants::twotonmb<batch_type>(), z);
            batch_type f = select(denormal, constants::twotonmbo3<batch_type>(), batch_type(1.));
#endif
            const batch_type CBRT2(bit_cast<float>(0x3fa14518));
            const batch_type CBRT4(bit_cast<float>(0x3fcb2ff5));
            const batch_type CBRT2I(bit_cast<float>(0x3f4b2ff5));
            const batch_type CBRT4I(bit_cast<float>(0x3f214518));
            using i_type = as_integer_t<batch_type>;
            i_type e;
            batch_type x = frexp(z, e);
            x = detail::horner<batch_type,
                               0x3ece0609,
                               0x3f91eb77,
                               0xbf745265,
                               0x3f0bf0fe,
                               0xbe09e49a>(x);
            auto flag = e >= i_type(0);
            i_type e1 = abs(e);
            i_type rem = e1;
            e1 /= i_type(3);
            rem -= e1 * i_type(3);
            e = e1 * sign(e);
            const batch_type cbrt2 = select(batch_bool_cast<float>(flag), CBRT2, CBRT2I);
            const batch_type cbrt4 = select(batch_bool_cast<float>(flag), CBRT4, CBRT4I);
            batch_type fact = select(batch_bool_cast<float>(rem == i_type(1)), cbrt2, batch_type(1.));
            fact = select(batch_bool_cast<float>(rem == i_type(2)), cbrt4, fact);
            x = ldexp(x * fact, e);
            x -= (x - z / (x * x)) * batch_type(1.f / 3.f);
#ifndef XSIMD_NO_DENORMALS
            x = (x | bitofsign(self)) * f;
#else
            x = x | bitofsign(self);
#endif
#ifndef XSIMD_NO_INFINITIES
            return select(self == batch_type(0.) || isinf(self), self, x);
#else
            return select(self == batch_type(0.), self, x);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> cbrt(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            batch_type z = abs(self);
#ifndef XSIMD_NO_DENORMALS
            auto denormal = z < constants::smallestposval<batch_type>();
            z = select(denormal, z * constants::twotonmb<batch_type>(), z);
            batch_type f = select(denormal, constants::twotonmbo3<batch_type>(), batch_type(1.));
#endif
            const batch_type CBRT2(bit_cast<double>(int64_t(0x3ff428a2f98d728b)));
            const batch_type CBRT4(bit_cast<double>(int64_t(0x3ff965fea53d6e3d)));
            const batch_type CBRT2I(bit_cast<double>(int64_t(0x3fe965fea53d6e3d)));
            const batch_type CBRT4I(bit_cast<double>(int64_t(0x3fe428a2f98d728b)));
            using i_type = as_integer_t<batch_type>;
            i_type e;
            batch_type x = frexp(z, e);
            x = detail::horner<batch_type,
                               0x3fd9c0c12122a4feull,
                               0x3ff23d6ee505873aull,
                               0xbfee8a4ca3ba37b8ull,
                               0x3fe17e1fc7e59d58ull,
                               0xbfc13c93386fdff6ull>(x);
            auto flag = e >= typename i_type::value_type(0);
            i_type e1 = abs(e);
            i_type rem = e1;
            e1 /= i_type(3);
            rem -= e1 * i_type(3);
            e = e1 * sign(e);
            const batch_type cbrt2 = select(batch_bool_cast<double>(flag), CBRT2, CBRT2I);
            const batch_type cbrt4 = select(batch_bool_cast<double>(flag), CBRT4, CBRT4I);
            batch_type fact = select(batch_bool_cast<double>(rem == i_type(1)), cbrt2, batch_type(1.));
            fact = select(batch_bool_cast<double>(rem == i_type(2)), cbrt4, fact);
            x = ldexp(x * fact, e);
            x -= (x - z / (x * x)) * batch_type(1. / 3.);
            x -= (x - z / (x * x)) * batch_type(1. / 3.);
#ifndef XSIMD_NO_DENORMALS
            x = (x | bitofsign(self)) * f;
#else
            x = x | bitofsign(self);
#endif
#ifndef XSIMD_NO_INFINITIES
            return select(self == batch_type(0.) || isinf(self), self, x);
#else
            return select(self == batch_type(0.), self, x);
#endif
        }

        // clip
        template <class A, class T>
        XSIMD_INLINE batch<T, A> clip(batch<T, A> const& self, batch<T, A> const& lo, batch<T, A> const& hi, requires_arch<common>) noexcept
        {
            return min(hi, max(self, lo));
        }

        // copysign
        template <class A, class T, class = std::enable_if_t<std::is_floating_point_v<T>>>
        XSIMD_INLINE batch<T, A> copysign(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return abs(self) | bitofsign(other);
        }

        // erf

        namespace detail
        {
            /* origin: boost/simd/arch/common/detail/common/erf_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            struct erf_kernel;

            template <class A>
            struct erf_kernel<batch<float, A>>
            {
                using batch_type = batch<float, A>;
                // computes erf(a0)/a0
                // x is sqr(a0) and 0 <= abs(a0) <= 2/3
                static XSIMD_INLINE batch_type erf1(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3f906eba, //   1.128379154774254e+00
                                          0xbec0937e, //  -3.761252839094832e-01
                                          0x3de70f22, //   1.128218315189123e-01
                                          0xbcdb61f4, //  -2.678010670585737e-02
                                          0x3ba4468d, //   5.013293006147870e-03
                                          0xba1fc83b //  -6.095205117313012e-04
                                          >(x);
                }

                // computes erfc(x)*exp(sqr(x))
                // x >=  2/3
                static XSIMD_INLINE batch_type erfc2(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3f0a0e8b, //   5.392844046572836e-01
                                          0xbf918a62, //  -1.137035586823118e+00
                                          0x3e243828, //   1.603704761054187e-01
                                          0x3ec4ca6e, //   3.843569094305250e-01
                                          0x3e1175c7, //   1.420508523645926e-01
                                          0x3e2006f0, //   1.562764709849380e-01
                                          0xbfaea865, //  -1.364514006347145e+00
                                          0x4050b063, //   3.260765682222576e+00
                                          0xc0cd1a85, //  -6.409487379234005e+00
                                          0x40d67e3b, //   6.702908785399893e+00
                                          0xc0283611 //  -2.628299919293280e+00
                                          >(x);
                }

                static XSIMD_INLINE batch_type erfc3(const batch_type& x) noexcept
                {
                    return (batch_type(1.) - x) * detail::horner<batch_type,
                                                                 0x3f7ffffe, //   9.9999988e-01
                                                                 0xbe036d7e, //  -1.2834737e-01
                                                                 0xbfa11698, //  -1.2585020e+00
                                                                 0xbffc9284, //  -1.9732213e+00
                                                                 0xc016c985, //  -2.3560498e+00
                                                                 0x3f2cff3b, //   6.7576951e-01
                                                                 0xc010d956, //  -2.2632651e+00
                                                                 0x401b5680, //   2.4271545e+00
                                                                 0x41aa8e55 //   2.1319498e+01
                                                                 >(x);
                }
            };

            template <class A>
            struct erf_kernel<batch<double, A>>
            {
                using batch_type = batch<double, A>;
                // computes erf(a0)/a0
                // x is sqr(a0) and 0 <= abs(a0) <= 0.65
                static XSIMD_INLINE batch_type erf1(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3ff20dd750429b61ull, // 1.12837916709551
                                          0x3fc16500f106c0a5ull, // 0.135894887627278
                                          0x3fa4a59a4f02579cull, // 4.03259488531795E-02
                                          0x3f53b7664358865aull, // 1.20339380863079E-03
                                          0x3f110512d5b20332ull // 6.49254556481904E-05
                                          >(x)
                        / detail::horner<batch_type,
                                         0x3ff0000000000000ull, // 1
                                         0x3fdd0a84eb1ca867ull, // 0.453767041780003
                                         0x3fb64536ca92ea2full, // 8.69936222615386E-02
                                         0x3f8166f75999dbd1ull, // 8.49717371168693E-03
                                         0x3f37ea4332348252ull // 3.64915280629351E-04
                                         >(x);
                }

                // computes erfc(x)*exp(x*x)
                // 0.65 <= abs(x) <= 2.2
                static XSIMD_INLINE batch_type erfc2(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3feffffffbbb552bull, // 0.999999992049799
                                          0x3ff54dfe9b258a60ull, // 1.33154163936765
                                          0x3fec1986509e687bull, // 0.878115804155882
                                          0x3fd53dd7a67c7e9full, // 0.331899559578213
                                          0x3fb2488a6b5cb5e5ull, // 7.14193832506776E-02
                                          0x3f7cf4cfe0aacbb4ull, // 7.06940843763253E-03
                                          0x0ull // 0
                                          >(x)
                        / detail::horner<batch_type,
                                         0x3ff0000000000000ull, // 1
                                         0x4003adeae79b9708ull, // 2.45992070144246
                                         0x40053b1052dca8bdull, // 2.65383972869776
                                         0x3ff9e677c2777c3cull, // 1.61876655543871
                                         0x3fe307622fcff772ull, // 0.594651311286482
                                         0x3fc033c113a7deeeull, // 0.126579413030178
                                         0x3f89a996639b0d00ull // 1.25304936549413E-02
                                         >(x);
                }

                // computes erfc(x)*exp(x*x)
                // 2.2 <= abs(x) <= 6
                static XSIMD_INLINE batch_type erfc3(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3fefff5a9e697ae2ull, // 0.99992114009714
                                          0x3ff9fa202deb88e5ull, // 1.62356584489367
                                          0x3ff44744306832aeull, // 1.26739901455873
                                          0x3fe29be1cff90d94ull, // 0.581528574177741
                                          0x3fc42210f88b9d43ull, // 0.157289620742839
                                          0x3f971d0907ea7a92ull, // 2.25716982919218E-02
                                          0x0ll // 0
                                          >(x)
                        / detail::horner<batch_type,
                                         0x3ff0000000000000ull, // 1
                                         0x400602f24bf3fdb6ull, // 2.75143870676376
                                         0x400afd487397568full, // 3.37367334657285
                                         0x400315ffdfd5ce91ull, // 2.38574194785344
                                         0x3ff0cfd4cb6cde9full, // 1.05074004614827
                                         0x3fd1d7ab774bb837ull, // 0.278788439273629
                                         0x3fa47bd61bbb3843ull // 4.00072964526861E-02
                                         >(x);
                }

                // computes erfc(rx)*exp(rx*rx)
                // x >=  6 rx = 1/x
                static XSIMD_INLINE batch_type erfc4(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0xbc7e4ad1ec7d0000ll, // -2.627435221016534e-17
                                          0x3fe20dd750429a16ll, // 5.641895835477182e-01
                                          0x3db60000e984b501ll, // 2.000889609806154e-11
                                          0xbfd20dd753ae5dfdll, // -2.820947949598745e-01
                                          0x3e907e71e046a820ll, // 2.457786367990903e-07
                                          0x3fdb1494cac06d39ll, // 4.231311779019112e-01
                                          0x3f34a451701654f1ll, // 3.149699042180451e-04
                                          0xbff105e6b8ef1a63ll, // -1.063940737150596e+00
                                          0x3fb505a857e9ccc8ll, // 8.211757799454056e-02
                                          0x40074fbabc514212ll, // 2.913930388669777e+00
                                          0x4015ac7631f7ac4fll, // 5.418419628850713e+00
                                          0xc0457e03041e9d8bll, // -4.298446704382794e+01
                                          0x4055803d26c4ec4fll, // 8.600373238783617e+01
                                          0xc0505fce04ec4ec5ll // -6.549694941594051e+01
                                          >(x);
                }
            };
        }
        /* origin: boost/simd/arch/common/simd/function/erf.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */

        template <class A>
        XSIMD_INLINE batch<float, A> erf(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            batch_type x = abs(self);
            batch_type r1(0.);
            auto test1 = x < batch_type(2.f / 3.f);
            if (any(test1))
            {
                r1 = self * detail::erf_kernel<batch_type>::erf1(x * x);
                if (all(test1))
                    return r1;
            }
            batch_type z = x / (batch_type(1.) + x);
            z -= batch_type(0.4f);
            batch_type r2 = batch_type(1.) - exp(-x * x) * detail::erf_kernel<batch_type>::erfc2(z);
            r2 = select(self < batch_type(0.), -r2, r2);
            r1 = select(test1, r1, r2);
#ifndef XSIMD_NO_INFINITIES
            r1 = select(xsimd::isinf(self), sign(self), r1);
#endif
            return r1;
        }

        template <class A>
        XSIMD_INLINE batch<double, A> erf(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            batch_type x = abs(self);
            batch_type xx = x * x;
            batch_type lim1(0.65);
            batch_type lim2(2.2);
            auto test1 = x < lim1;
            batch_type r1(0.);
            if (any(test1))
            {
                r1 = self * detail::erf_kernel<batch_type>::erf1(xx);
                if (all(test1))
                    return r1;
            }
            auto test2 = x < lim2;
            auto test3 = test2 && !test1;
            batch_type ex = exp(-xx);
            if (any(test3))
            {
                batch_type z = batch_type(1.) - ex * detail::erf_kernel<batch_type>::erfc2(x);
                batch_type r2 = select(self < batch_type(0.), -z, z);
                r1 = select(test1, r1, r2);
                if (all(test1 || test3))
                    return r1;
            }
            batch_type z = batch_type(1.) - ex * detail::erf_kernel<batch_type>::erfc3(x);
            z = select(self < batch_type(0.), -z, z);
#ifndef XSIMD_NO_INFINITIES
            z = select(xsimd::isinf(self), sign(self), z);
#endif
            return select(test2, r1, z);
        }

        // erfc
        template <class A>
        XSIMD_INLINE batch<float, A> erfc(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            batch_type x = abs(self);
            auto test0 = self < batch_type(0.);
            batch_type r1(0.);
            auto test1 = 3.f * x < 2.f;
            batch_type z = x / (batch_type(1.) + x);
            if (any(test1))
            {
                r1 = detail::erf_kernel<batch_type>::erfc3(z);
                if (all(test1))
                    return select(test0, batch_type(2.) - r1, r1);
            }

            z -= batch_type(0.4f);
            batch_type r2 = exp(-x * x) * detail::erf_kernel<batch_type>::erfc2(z);
            r1 = select(test1, r1, r2);
#ifndef XSIMD_NO_INFINITIES
            r1 = select(x == constants::infinity<batch_type>(), batch_type(0.), r1);
#endif
            return select(test0, batch_type(2.) - r1, r1);
        }

        template <class A>
        XSIMD_INLINE batch<double, A> erfc(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            batch_type x = abs(self);
            batch_type xx = x * x;
            batch_type lim1(0.65);
            batch_type lim2(2.2);
            auto test0 = self < batch_type(0.);
            auto test1 = x < lim1;
            batch_type r1(0.);
            if (any(test1))
            {
                r1 = batch_type(1.) - x * detail::erf_kernel<batch_type>::erf1(xx);
                if (all(test1))
                    return select(test0, batch_type(2.) - r1, r1);
            }
            auto test2 = x < lim2;
            auto test3 = test2 && !test1;
            batch_type ex = exp(-xx);
            if (any(test3))
            {
                batch_type z = ex * detail::erf_kernel<batch_type>::erfc2(x);
                r1 = select(test1, r1, z);
                if (all(test1 || test3))
                    return select(test0, batch_type(2.) - r1, r1);
            }
            batch_type z = ex * detail::erf_kernel<batch_type>::erfc3(x);
            r1 = select(test2, r1, z);
#ifndef XSIMD_NO_INFINITIES
            r1 = select(x == constants::infinity<batch_type>(), batch_type(0.), r1);
#endif
            return select(test0, batch_type(2.) - r1, r1);
        }

        // estrin
        namespace detail
        {

            template <class B>
            struct estrin
            {
                B x;

                template <typename... Ts>
                XSIMD_INLINE B operator()(const Ts&... coefs) noexcept
                {
                    return eval(coefs...);
                }

            private:
                XSIMD_INLINE B eval(const B& c0) noexcept
                {
                    return c0;
                }

                XSIMD_INLINE B eval(const B& c0, const B& c1) noexcept
                {
                    return fma(x, c1, c0);
                }

                template <size_t... Is, class Tuple>
                XSIMD_INLINE B eval(std::index_sequence<Is...>, const Tuple& tuple)
                {
                    return estrin { x * x }(std::get<Is>(tuple)...);
                }

                template <class... Args>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple) noexcept
                {
                    return eval(std::make_index_sequence<sizeof...(Args)>(), tuple);
                }

                template <class... Args>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple, const B& c0) noexcept
                {
                    return eval(std::tuple_cat(tuple, std::make_tuple(eval(c0))));
                }

                template <class... Args>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple, const B& c0, const B& c1) noexcept
                {
                    return eval(std::tuple_cat(tuple, std::make_tuple(eval(c0, c1))));
                }

                template <class... Args, class... Ts>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple, const B& c0, const B& c1, const Ts&... coefs) noexcept
                {
                    return eval(std::tuple_cat(tuple, std::make_tuple(eval(c0, c1))), coefs...);
                }

                template <class... Ts>
                XSIMD_INLINE B eval(const B& c0, const B& c1, const Ts&... coefs) noexcept
                {
                    return eval(std::make_tuple(eval(c0, c1)), coefs...);
                }
            };
        }

        template <class T, class A, uint64_t... Coefs>
        XSIMD_INLINE batch<T, A> estrin(const batch<T, A>& self) noexcept
        {
            using batch_type = batch<T, A>;
            return detail::estrin<batch_type> { self }(detail::coef<batch_type, Coefs>()...);
        }

        // exp
        /* origin: boost/simd/arch/common/detail/simd/expo_base.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        namespace detail
        {
            enum exp_reduction_tag
            {
                exp_tag,
                exp2_tag,
                exp10_tag
            };

            template <class B, exp_reduction_tag Tag>
            struct exp_reduction_base;

            template <class B>
            struct exp_reduction_base<B, exp_tag>
            {
                static constexpr B maxlog() noexcept
                {
                    return constants::maxlog<B>();
                }

                static constexpr B minlog() noexcept
                {
                    return constants::minlog<B>();
                }
            };

            template <class B>
            struct exp_reduction_base<B, exp10_tag>
            {
                static constexpr B maxlog() noexcept
                {
                    return constants::maxlog10<B>();
                }

                static constexpr B minlog() noexcept
                {
                    return constants::minlog10<B>();
                }
            };

            template <class B>
            struct exp_reduction_base<B, exp2_tag>
            {
                static constexpr B maxlog() noexcept
                {
                    return constants::maxlog2<B>();
                }

                static constexpr B minlog() noexcept
                {
                    return constants::minlog2<B>();
                }
            };

            template <class T, class A, exp_reduction_tag Tag>
            struct exp_reduction;

            template <class A>
            struct exp_reduction<float, A, exp_tag> : exp_reduction_base<batch<float, A>, exp_tag>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type y = detail::horner<batch_type,
                                                  0x3f000000, //  5.0000000e-01
                                                  0x3e2aa9a5, //  1.6666277e-01
                                                  0x3d2aa957, //  4.1665401e-02
                                                  0x3c098d8b, //  8.3955629e-03
                                                  0x3ab778cf //  1.3997796e-03
                                                  >(x);
                    return ++fma(y, x * x, x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp range reduction");
                    x = fnma(k, constants::log_2hi<batch_type>(), a);
                    detail::reassociation_barrier(x, "compensated exp range reduction");
                    x = fnma(k, constants::log_2lo<batch_type>(), x);
                    return k;
                }
            };

            template <class A>
            struct exp_reduction<float, A, exp10_tag> : exp_reduction_base<batch<float, A>, exp10_tag>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    return ++(detail::horner<batch_type,
                                             0x40135d8e, //    2.3025851e+00
                                             0x4029a926, //    2.6509490e+00
                                             0x400237da, //    2.0346589e+00
                                             0x3f95eb4c, //    1.1712432e+00
                                             0x3f0aacef, //    5.4170126e-01
                                             0x3e54dff1 //    2.0788552e-01
                                             >(x)
                              * x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog10_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp10 range reduction");
                    x = fnma(k, constants::log10_2hi<batch_type>(), a);
                    detail::reassociation_barrier(x, "compensated exp10 range reduction");
                    x -= k * constants::log10_2lo<batch_type>();
                    return k;
                }
            };

            template <class A>
            struct exp_reduction<float, A, exp2_tag> : exp_reduction_base<batch<float, A>, exp2_tag>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type y = detail::horner<batch_type,
                                                  0x3e75fdf1, //    2.4022652e-01
                                                  0x3d6356eb, //    5.5502813e-02
                                                  0x3c1d9422, //    9.6178371e-03
                                                  0x3ab01218, //    1.3433127e-03
                                                  0x3922c8c4 //    1.5524315e-04
                                                  >(x);
                    return ++fma(y, x * x, x * constants::log_2<batch_type>());
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(a);
                    detail::reassociation_barrier(k, "compensated exp2 range reduction");
                    x = (a - k);
                    return k;
                }
            };

            template <class A>
            struct exp_reduction<double, A, exp_tag> : exp_reduction_base<batch<double, A>, exp_tag>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type t = x * x;
                    return fnma(t,
                                detail::horner<batch_type,
                                               0x3fc555555555553eull,
                                               0xbf66c16c16bebd93ull,
                                               0x3f11566aaf25de2cull,
                                               0xbebbbd41c5d26bf1ull,
                                               0x3e66376972bea4d0ull>(t),
                                x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& hi, batch_type& lo, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp range reduction");
                    hi = fnma(k, constants::log_2hi<batch_type>(), a);
                    detail::reassociation_barrier(hi, "compensated exp range reduction");
                    lo = k * constants::log_2lo<batch_type>();
                    x = hi - lo;
                    return k;
                }

                static XSIMD_INLINE batch_type finalize(const batch_type& x, const batch_type& c, const batch_type& hi, const batch_type& lo) noexcept
                {
                    return batch_type(1.) - (((lo - (x * c) / (batch_type(2.) - c)) - hi));
                }
            };

            template <class A>
            struct exp_reduction<double, A, exp10_tag> : exp_reduction_base<batch<double, A>, exp10_tag>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type xx = x * x;
                    batch_type px = x * detail::horner<batch_type, 0x40a2b4798e134a01ull, 0x40796b7a050349e4ull, 0x40277d9474c55934ull, 0x3fa4fd75f3062dd4ull>(xx);
                    batch_type x2 = px / (detail::horner1<batch_type, 0x40a03f37650df6e2ull, 0x4093e05eefd67782ull, 0x405545fdce51ca08ull>(xx) - px);
                    return ++(x2 + x2);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type&, batch_type&, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog10_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp10 range reduction");
                    x = fnma(k, constants::log10_2hi<batch_type>(), a);
                    detail::reassociation_barrier(x, "compensated exp10 range reduction");
                    x = fnma(k, constants::log10_2lo<batch_type>(), x);
                    return k;
                }

                static XSIMD_INLINE batch_type finalize(const batch_type&, const batch_type& c, const batch_type&, const batch_type&) noexcept
                {
                    return c;
                }
            };

            template <class A>
            struct exp_reduction<double, A, exp2_tag> : exp_reduction_base<batch<double, A>, exp2_tag>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type t = x * x;
                    return fnma(t,
                                detail::horner<batch_type,
                                               0x3fc555555555553eull,
                                               0xbf66c16c16bebd93ull,
                                               0x3f11566aaf25de2cull,
                                               0xbebbbd41c5d26bf1ull,
                                               0x3e66376972bea4d0ull>(t),
                                x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type&, batch_type&, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(a);
                    x = (a - k) * constants::log_2<batch_type>();
                    detail::reassociation_barrier(x, "keep reduced exponent ordered before finalize");
                    return k;
                }

                static XSIMD_INLINE batch_type finalize(const batch_type& x, const batch_type& c, const batch_type&, const batch_type&) noexcept
                {
                    return batch_type(1.) + x + x * c / (batch_type(2.) - c);
                }
            };

            template <exp_reduction_tag Tag, class A>
            XSIMD_INLINE batch<float, A> exp(batch<float, A> const& self) noexcept
            {
                using batch_type = batch<float, A>;
                using reducer_t = exp_reduction<float, A, Tag>;
                batch_type x;
                batch_type k = reducer_t::reduce(self, x);
                x = reducer_t::approx(x);
                x = select(self <= reducer_t::minlog(), batch_type(0.), ldexp(x, to_int(k)));
#ifndef __FAST_MATH__
                x = select(self >= reducer_t::maxlog(), constants::infinity<batch_type>(), x);
#endif
                return x;
            }

            template <exp_reduction_tag Tag, class A>
            XSIMD_INLINE batch<double, A> exp(batch<double, A> const& self) noexcept
            {
                using batch_type = batch<double, A>;
                using reducer_t = exp_reduction<double, A, Tag>;
                batch_type hi, lo, x;
                batch_type k = reducer_t::reduce(self, hi, lo, x);
                batch_type c = reducer_t::approx(x);
                c = reducer_t::finalize(x, c, hi, lo);
                c = select(self <= reducer_t::minlog(), batch_type(0.), ldexp(c, to_int(k)));
#ifndef __FAST_MATH__
                c = select(self >= reducer_t::maxlog(), constants::infinity<batch_type>(), c);
#endif
                return c;
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> exp(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::exp<detail::exp_tag>(self);
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> exp(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            auto isincos = sincos(self.imag());
            return exp(self.real()) * batch_type(std::get<1>(isincos), std::get<0>(isincos));
        }

        // exp10
        template <class A, class T>
        XSIMD_INLINE batch<T, A> exp10(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            batch_type out = detail::exp<detail::exp10_tag>(self);
            detail::reassociation_barrier(out, "prevent folding exp10 for literal inputs");
            return out;
        }

        // exp2
        template <class A, class T>
        XSIMD_INLINE batch<T, A> exp2(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::exp<detail::exp2_tag>(self);
        }

        // expm1
        namespace detail
        {
            /* origin: boost/simd/arch/common/detail/common/expm1_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class A>
            static XSIMD_INLINE batch<float, A> expm1(const batch<float, A>& a) noexcept
            {
                using batch_type = batch<float, A>;
                batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                batch_type x = fnma(k, constants::log_2hi<batch_type>(), a);
                x = fnma(k, constants::log_2lo<batch_type>(), x);
                batch_type hx = x * batch_type(0.5);
                batch_type hxs = x * hx;
                batch_type r = detail::horner<batch_type,
                                              0X3F800000UL, // 1
                                              0XBD08887FUL, // -3.3333298E-02
                                              0X3ACF6DB4UL // 1.582554
                                              >(hxs);
                batch_type t = fnma(r, hx, batch_type(3.));
                batch_type e = hxs * ((r - t) / (batch_type(6.) - x * t));
                e = fms(x, e, hxs);
                using i_type = as_integer_t<batch_type>;
                i_type ik = to_int(k);
                batch_type two2mk = ::xsimd::bitwise_cast<float>((constants::maxexponent<batch_type>() - ik) << constants::nmb<batch_type>());
                batch_type y = batch_type(1.) - two2mk - (e - x);
                return ldexp(y, ik);
            }

            template <class A>
            static XSIMD_INLINE batch<double, A> expm1(const batch<double, A>& a) noexcept
            {
                using batch_type = batch<double, A>;
                batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                batch_type hi = fnma(k, constants::log_2hi<batch_type>(), a);
                batch_type lo = k * constants::log_2lo<batch_type>();
                batch_type x = hi - lo;
                batch_type hxs = x * x * batch_type(0.5);
                batch_type r = detail::horner<batch_type,
                                              0X3FF0000000000000ULL,
                                              0XBFA11111111110F4ULL,
                                              0X3F5A01A019FE5585ULL,
                                              0XBF14CE199EAADBB7ULL,
                                              0X3ED0CFCA86E65239ULL,
                                              0XBE8AFDB76E09C32DULL>(hxs);
                batch_type t = batch_type(3.) - r * batch_type(0.5) * x;
                batch_type e = hxs * ((r - t) / (batch_type(6) - x * t));
                batch_type c = (hi - x) - lo;
                e = (x * (e - c) - c) - hxs;
                using i_type = as_integer_t<batch_type>;
                i_type ik = to_int(k);
                batch_type two2mk = ::xsimd::bitwise_cast<double>((constants::maxexponent<batch_type>() - ik) << constants::nmb<batch_type>());
                batch_type ct1 = batch_type(1.) - two2mk - (e - x);
                batch_type ct2 = ++(x - (e + two2mk));
                batch_type y = select(k < batch_type(20.), ct1, ct2);
                return ldexp(y, ik);
            }

        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> expm1(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            auto x = detail::expm1(self);
#ifndef __FAST_MATH__
            x = select(self > constants::maxlog<batch_type>(), constants::infinity<batch_type>(), x);
#endif
            return select(self < constants::logeps<batch_type>(), batch_type(-1.), x);
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> expm1(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = typename batch_type::real_batch;
            real_batch isin = sin(z.imag());
            real_batch rem1 = expm1(z.real());
            real_batch re = rem1 + 1.;
            real_batch si = sin(z.imag() * 0.5);
            return { rem1 - 2. * re * si * si, re * isin };
        }

        // polar
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> polar(const batch<T, A>& r, const batch<T, A>& theta, requires_arch<common>) noexcept
        {
            auto sincosTheta = sincos(theta);
            return { r * sincosTheta.second, r * sincosTheta.first };
        }

        // fdim
        template <class A, class T>
        XSIMD_INLINE batch<T, A> fdim(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return fmax(batch<T, A>(0), self - other);
        }

        // fmod
        template <class A, class T>
        XSIMD_INLINE batch<T, A> fmod(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return fnma(trunc(self / other), other, self);
        }

        // frexp
        /* origin: boost/simd/arch/common/simd/function/ifrexp.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A, class T>
        XSIMD_INLINE batch<T, A> frexp(const batch<T, A>& self, batch<as_integer_t<T>, A>& exp, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            using int_type = as_integer_t<T>;
            using i_type = batch<int_type, A>;
            i_type m1f = constants::mask1frexp<batch_type>();
            i_type r1 = m1f & ::xsimd::bitwise_cast<int_type>(self);
            batch_type x = self & ::xsimd::bitwise_cast<T>(~m1f);
            exp = (r1 >> constants::nmb<batch_type>()) - constants::maxexponentm1<batch_type>();
            exp = select(batch_bool_cast<typename i_type::value_type>(self != batch_type(0.)), exp, i_type(typename i_type::value_type(0)));
            return select((self != batch_type(0.)), x | ::xsimd::bitwise_cast<T>(constants::mask2frexp<batch_type>()), batch_type(0.));
        }

        // from bool
        template <class A, class T>
        XSIMD_INLINE batch<T, A> from_bool(batch_bool<T, A> const& self, requires_arch<common>) noexcept
        {
            return batch<T, A>((typename batch<T, A>::register_type)self.data) & batch<T, A>(1);
        }

        // horner
        template <class T, class A, uint64_t... Coefs>
        XSIMD_INLINE batch<T, A> horner(const batch<T, A>& self) noexcept
        {
            return detail::horner<batch<T, A>, Coefs...>(self);
        }

        // hypot
        template <class A, class T>
        XSIMD_INLINE batch<T, A> hypot(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return sqrt(fma(self, self, other * other));
        }

        // ipow
        template <class A, class T, class ITy>
        XSIMD_INLINE batch<T, A> ipow(batch<T, A> const& self, ITy other, requires_arch<common>) noexcept
        {
            return ::xsimd::detail::ipow(self, other);
        }

        // ldexp
        /* origin: boost/simd/arch/common/simd/function/ldexp.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A, class T>
        XSIMD_INLINE batch<T, A> ldexp(const batch<T, A>& self, const batch<as_integer_t<T>, A>& other, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            using itype = as_integer_t<batch_type>;
            itype ik = other + constants::maxexponent<T>();
            ik = ik << constants::nmb<T>();
            return self * ::xsimd::bitwise_cast<T>(ik);
        }

        // lgamma
        template <class A, class T>
        XSIMD_INLINE batch<T, A> lgamma(batch<T, A> const& self, requires_arch<common>) noexcept;

        namespace detail
        {
            /* origin: boost/simd/arch/common/detail/common/gammaln_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class A>
            static XSIMD_INLINE batch<float, A> gammalnB(const batch<float, A>& x) noexcept
            {
                return horner<batch<float, A>,
                              0x3ed87730, //    4.227843421859038E-001
                              0x3ea51a64, //    3.224669577325661E-001,
                              0xbd89f07e, //   -6.735323259371034E-002,
                              0x3ca89ed8, //    2.058355474821512E-002,
                              0xbbf164fd, //   -7.366775108654962E-003,
                              0x3b3ba883, //    2.863437556468661E-003,
                              0xbaabeab1, //   -1.311620815545743E-003,
                              0x3a1ebb94 //    6.055172732649237E-004
                              >(x);
            }

            template <class A>
            static XSIMD_INLINE batch<float, A> gammalnC(const batch<float, A>& x) noexcept
            {
                return horner<batch<float, A>,
                              0xbf13c468, //   -5.772156501719101E-001
                              0x3f528d34, //    8.224670749082976E-001,
                              0xbecd27a8, //   -4.006931650563372E-001,
                              0x3e8a898b, //    2.705806208275915E-001,
                              0xbe53c04f, //   -2.067882815621965E-001,
                              0x3e2d4dab, //    1.692415923504637E-001,
                              0xbe22d329, //   -1.590086327657347E-001,
                              0x3e0c3c4f //    1.369488127325832E-001
                              >(x);
            }

            template <class A>
            static XSIMD_INLINE batch<float, A> gammaln2(const batch<float, A>& x) noexcept
            {
                return horner<batch<float, A>,
                              0x3daaaa94, //   8.333316229807355E-002f
                              0xbb358701, //  -2.769887652139868E-003f,
                              0x3a31fd69 //   6.789774945028216E-004f
                              >(x);
            }

            template <class A>
            static XSIMD_INLINE batch<double, A> gammaln1(const batch<double, A>& x) noexcept
            {
                return horner<batch<double, A>,
                              0xc12a0c675418055eull, //  -8.53555664245765465627E5
                              0xc13a45890219f20bull, //  -1.72173700820839662146E6,
                              0xc131bc82f994db51ull, //  -1.16237097492762307383E6,
                              0xc1143d73f89089e5ull, //  -3.31612992738871184744E5,
                              0xc0e2f234355bb93eull, //  -3.88016315134637840924E4,
                              0xc09589018ff36761ull //  -1.37825152569120859100E3
                              >(x)
                    / horner<batch<double, A>,
                             0xc13ece4b6a11e14aull, //  -2.01889141433532773231E6
                             0xc1435255892ff34cull, //  -2.53252307177582951285E6,
                             0xc131628671950043ull, //  -1.13933444367982507207E6,
                             0xc10aeb84b9744c9bull, //  -2.20528590553854454839E5,
                             0xc0d0aa0d7b89d757ull, //  -1.70642106651881159223E4,
                             0xc075fd0d1cf312b2ull, //  -3.51815701436523470549E2,
                             0x3ff0000000000000ull //   1.00000000000000000000E0
                             >(x);
            }

            template <class A>
            static XSIMD_INLINE batch<double, A> gammalnA(const batch<double, A>& x) noexcept
            {
                return horner<batch<double, A>,
                              0x3fb555555555554bull, //    8.33333333333331927722E-2
                              0xbf66c16c16b0a5a1ull, //   -2.77777777730099687205E-3,
                              0x3f4a019f20dc5ebbull, //    7.93650340457716943945E-4,
                              0xbf437fbdb580e943ull, //   -5.95061904284301438324E-4,
                              0x3f4a985027336661ull //    8.11614167470508450300E-4
                              >(x);
            }

            /* origin: boost/simd/arch/common/simd/function/gammaln.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            struct lgamma_impl;

            template <class A>
            struct lgamma_impl<batch<float, A>>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type compute(const batch_type& a) noexcept
                {
                    auto inf_result = (a <= batch_type(0.)) && is_flint(a);
                    batch_type x = select(inf_result, constants::nan<batch_type>(), a);
                    batch_type q = abs(x);
#ifndef XSIMD_NO_INFINITIES
                    inf_result = (x == constants::infinity<batch_type>()) || inf_result;
#endif
                    auto ltza = a < batch_type(0.);
                    batch_type r(0);
                    batch_type r1 = other(q);
                    if (any(ltza))
                    {
#ifdef __FAST_MATH__
                        r = negative(q, r1);
#else
                        r = select(inf_result, constants::infinity<batch_type>(), negative(q, r1));
#endif
                        if (all(ltza))
                            return r;
                    }
                    batch_type r2 = select(ltza, r, r1);
#ifdef __FAST_MATH__
                    return r2;
#else
                    return select(a == constants::minusinfinity<batch_type>(), constants::nan<batch_type>(), select(inf_result, constants::infinity<batch_type>(), r2));
#endif
                }

            private:
                static XSIMD_INLINE batch_type negative(const batch_type& q, const batch_type& w) noexcept
                {
                    batch_type p = floor(q);
                    batch_type z = q - p;
                    auto test2 = z < batch_type(0.5);
                    z = select(test2, z - batch_type(1.), z);
                    z = q * sin(z, trigo_pi_tag());
                    return -log(constants::invpi<batch_type>() * abs(z)) - w;
                }

                static XSIMD_INLINE batch_type other(const batch_type& x) noexcept
                {
                    auto xlt650 = (x < batch_type(6.5));
                    batch_type r0x = x;
                    batch_type r0z = x;
                    batch_type r0s = batch_type(1.);
                    batch_type r1 = batch_type(0.);
                    batch_type p = constants::nan<batch_type>();
                    if (any(xlt650))
                    {
                        batch_type z = batch_type(1.);
                        batch_type tx = select(xlt650, x, batch_type(0.));
                        batch_type nx = batch_type(0.);
                        const batch_type _075 = batch_type(0.75);
                        const batch_type _150 = batch_type(1.50);
                        const batch_type _125 = batch_type(1.25);
                        const batch_type _250 = batch_type(2.50);
                        auto xge150 = (x >= _150);
                        auto txgt250 = (tx > _250);

                        // x >= 1.5
                        while (any(xge150 && txgt250))
                        {
                            nx = select(txgt250, nx - batch_type(1.), nx);
                            tx = select(txgt250, x + nx, tx);
                            z = select(txgt250, z * tx, z);
                            txgt250 = (tx > _250);
                        }
                        r0x = select(xge150, x + nx - batch_type(2.), x);
                        r0z = select(xge150, z, r0z);
                        r0s = select(xge150, batch_type(1.), r0s);

                        // x >= 1.25 && x < 1.5
                        auto xge125 = (x >= _125);
                        auto xge125t = xge125 && !xge150;
                        if (any(xge125))
                        {
                            r0x = select(xge125t, x - batch_type(1.), r0x);
                            r0z = select(xge125t, z * x, r0z);
                            r0s = select(xge125t, batch_type(-1.), r0s);
                        }

                        // x >= 0.75 && x < 1.5
                        batch_bool<float, A> kernelC(false);
                        auto xge075 = (x >= _075);
                        auto xge075t = xge075 && !xge125;
                        if (any(xge075t))
                        {
                            kernelC = xge075t;
                            r0x = select(xge075t, x - batch_type(1.), x);
                            r0z = select(xge075t, batch_type(1.), r0z);
                            r0s = select(xge075t, batch_type(-1.), r0s);
                            p = gammalnC(r0x);
                        }

                        // tx < 1.5 && x < 0.75
                        auto txlt150 = (tx < _150) && !xge075;
                        if (any(txlt150))
                        {
                            auto orig = txlt150;
                            while (any(txlt150))
                            {
                                z = select(txlt150, z * tx, z);
                                nx = select(txlt150, nx + batch_type(1.), nx);
                                tx = select(txlt150, x + nx, tx);
                                txlt150 = (tx < _150) && !xge075;
                            }
                            r0x = select(orig, r0x + nx - batch_type(2.), r0x);
                            r0z = select(orig, z, r0z);
                            r0s = select(orig, batch_type(-1.), r0s);
                        }
                        p = select(kernelC, p, gammalnB(r0x));
                        if (all(xlt650))
                            return fma(r0x, p, r0s * log(abs(r0z)));
                    }
                    r0z = select(xlt650, abs(r0z), x);
                    batch_type m = log(r0z);
                    r1 = fma(r0x, p, r0s * m);
                    batch_type r2 = fma(x - batch_type(0.5), m, constants::logsqrt2pi<batch_type>() - x);
                    r2 += gammaln2(batch_type(1.) / (x * x)) / x;
                    return select(xlt650, r1, r2);
                }
            };

            template <class A>
            struct lgamma_impl<batch<double, A>>
            {
                using batch_type = batch<double, A>;

                static XSIMD_INLINE batch_type compute(const batch_type& a) noexcept
                {
                    auto inf_result = (a <= batch_type(0.)) && is_flint(a);
                    batch_type x = select(inf_result, constants::nan<batch_type>(), a);
                    batch_type q = abs(x);
#ifndef XSIMD_NO_INFINITIES
                    inf_result = (q == constants::infinity<batch_type>());
#endif
                    auto test = (a < batch_type(-34.));
                    batch_type r = constants::nan<batch_type>();
                    if (any(test))
                    {
                        r = large_negative(q);
                        if (all(test))
                            return select(inf_result, constants::nan<batch_type>(), r);
                    }
                    batch_type r1 = other(a);
                    batch_type r2 = select(test, r, r1);
#ifdef __FAST_MATH__
                    return r2;
#else
                    return select(a == constants::minusinfinity<batch_type>(), constants::nan<batch_type>(), select(inf_result, constants::infinity<batch_type>(), r2));
#endif
                }

            private:
                // FIXME: cannot mark this one as XSIMD_INLINE because there's a
                // recursive loop on `lgamma'.
                static inline batch_type large_negative(const batch_type& q) noexcept
                {
                    batch_type w = lgamma(q);
                    batch_type p = floor(q);
                    batch_type z = q - p;
                    auto test2 = (z < batch_type(0.5));
                    z = select(test2, z - batch_type(1.), z);
                    z = q * sin(z, trigo_pi_tag());
                    z = abs(z);
                    return constants::logpi<batch_type>() - log(z) - w;
                }

                static XSIMD_INLINE batch_type other(const batch_type& xx) noexcept
                {
                    batch_type x = xx;
                    auto test = (x < batch_type(13.));
                    batch_type r1 = batch_type(0.);
                    if (any(test))
                    {
                        batch_type z = batch_type(1.);
                        batch_type p = batch_type(0.);
                        batch_type u = select(test, x, batch_type(0.));
                        auto test1 = (u >= batch_type(3.));
                        while (any(test1))
                        {
                            p = select(test1, p - batch_type(1.), p);
                            u = select(test1, x + p, u);
                            z = select(test1, z * u, z);
                            test1 = (u >= batch_type(3.));
                        }

                        auto test2 = (u < batch_type(2.));
                        while (any(test2))
                        {
                            z = select(test2, z / u, z);
                            p = select(test2, p + batch_type(1.), p);
                            u = select(test2, x + p, u);
                            test2 = (u < batch_type(2.));
                        }

                        z = abs(z);
                        x += p - batch_type(2.);
                        r1 = x * gammaln1(x) + log(z);
                        if (all(test))
                            return r1;
                    }
                    batch_type r2 = fma(xx - batch_type(0.5), log(xx), constants::logsqrt2pi<batch_type>() - xx);
                    batch_type p = batch_type(1.) / (xx * xx);
                    r2 += gammalnA(p) / xx;
                    return select(test, r1, r2);
                }
            };
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> lgamma(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::lgamma_impl<batch<T, A>>::compute(self);
        }

        // log
        /* origin: boost/simd/arch/common/simd/function/log.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> log(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(23), k);
                x = select(test, x * batch_type(8388608ul), x);
            }
#endif
            i_type ix = ::xsimd::bitwise_cast<int_type>(x);
            ix += 0x3f800000 - 0x3f3504f3;
            k += (ix >> 23) - 0x7f;
            ix = (ix & i_type(0x007fffff)) + 0x3f3504f3;
            x = ::xsimd::bitwise_cast<float>(ix);
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "keep compensated k conversion before split log(2) scaling");
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, (hfsq + R), dk * constants::log_2lo<batch_type>()) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;

            batch_type x = self;
            i_type hx = ::xsimd::bitwise_cast<int_type>(x) >> 32;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(54), k);
                x = select(test, x * batch_type(18014398509481984ull), x);
            }
#endif
            hx += 0x3ff00000 - 0x3fe6a09e;
            k += (hx >> 20) - 0x3ff;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "keep compensated k conversion before split log(2) scaling");
            hx = (hx & i_type(0x000fffff)) + 0x3fe6a09e;
            x = ::xsimd::bitwise_cast<double>(hx << 32 | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(x)));

            batch_type f = --x;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;

            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, (hfsq + R), dk * constants::log_2lo<batch_type>()) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            return batch<std::complex<T>, A>(log(abs(z)), atan2(z.imag(), z.real()));
        }

        // log2
        template <class A>
        XSIMD_INLINE batch<float, A> log2(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(25), k);
                x = select(test, x * batch_type(33554432ul), x);
            }
#endif
            i_type ix = ::xsimd::bitwise_cast<int_type>(x);
            ix += 0x3f800000 - 0x3f3504f3;
            k += (ix >> 23) - 0x7f;
            ix = (ix & i_type(0x007fffff)) + 0x3f3504f3;
            x = ::xsimd::bitwise_cast<float>(ix);
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t1 + t2;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            batch_type r = fma(fms(s, hfsq + R, hfsq) + f, constants::invlog_2<batch_type>(), dk);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log2(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type hx = ::xsimd::bitwise_cast<int_type>(x) >> 32;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<typename i_type::value_type>(test), k - i_type(54), k);
                x = select(test, x * batch_type(18014398509481984ull), x);
            }
#endif
            hx += 0x3ff00000 - 0x3fe6a09e;
            k += (hx >> 20) - 0x3ff;
            hx = (hx & i_type(0x000fffff)) + 0x3fe6a09e;
            x = ::xsimd::bitwise_cast<double>(hx << 32 | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(x)));
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type hi = f - hfsq;
            hi = hi & ::xsimd::bitwise_cast<double>((constants::allbits<i_type>() << 32));
            batch_type lo = fma(s, hfsq + R, f - hi - hfsq);
            batch_type val_hi = hi * constants::invlog_2hi<batch_type>();
            batch_type val_lo = fma(lo + hi, constants::invlog_2lo<batch_type>(), lo * constants::invlog_2hi<batch_type>());
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "Kahan compensated log2 summation");
            batch_type w1 = dk + val_hi;
            detail::reassociation_barrier(w1, "Kahan compensated log2 summation");
            val_lo += (dk - w1) + val_hi;
            val_hi = w1;
            batch_type r = val_lo + val_hi;
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        namespace detail
        {
            template <class T, class A>
            XSIMD_INLINE batch<T, A> logN_complex_impl(const batch<T, A>& z, typename batch<T, A>::value_type base) noexcept
            {
                using batch_type = batch<T, A>;
                using rv_type = typename batch_type::value_type;
                return log(z) / batch_type(rv_type(base));
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log2(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            return detail::logN_complex_impl(self, std::log(2));
        }

        // log10
        /* origin: FreeBSD /usr/src/lib/msun/src/e_log10f.c */
        /*
         * ====================================================
         * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
         *
         * Developed at SunPro, a Sun Microsystems, Inc. business.
         * Permission to use, copy, modify, and distribute this
         * software is freely granted, provided that this notice
         * is preserved.
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> log10(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            const batch_type
                ivln10hi(4.3432617188e-01f),
                ivln10lo(-3.1689971365e-05f),
                log10_2hi(3.0102920532e-01f),
                log10_2lo(7.9034151668e-07f);
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(25), k);
                x = select(test, x * batch_type(33554432ul), x);
            }
#endif
            i_type ix = ::xsimd::bitwise_cast<int_type>(x);
            ix += 0x3f800000 - 0x3f3504f3;
            k += (ix >> 23) - 0x7f;
            ix = (ix & i_type(0x007fffff)) + 0x3f3504f3;
            x = ::xsimd::bitwise_cast<float>(ix);
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t2 + t1;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type hibits = f - hfsq;
            hibits &= ::xsimd::bitwise_cast<float>(i_type(0xfffff000));
            batch_type lobits = fma(s, hfsq + R, f - hibits - hfsq);
            batch_type r = fma(dk, log10_2hi,
                               fma(hibits, ivln10hi,
                                   fma(lobits, ivln10hi,
                                       fma(lobits + hibits, ivln10lo, dk * log10_2lo))));
#ifndef XSIMD_NO_INFINITIES
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
#else
            assert(all(isnez) && "Calling log10 on a batch with zero value while XSIMD_NO_INFINITIES is active");
            batch_type zz = r;
#endif
#ifndef XSIMD_NO_NANS
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#else
            assert(all(self >= batch_type(0.)) && "Calling log10 on a batch with negative value while XSIMD_NO_NANS is active");
            return zz;
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log10(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            const batch_type
                ivln10hi(4.34294481878168880939e-01),
                ivln10lo(2.50829467116452752298e-11),
                log10_2hi(3.01029995663611771306e-01),
                log10_2lo(3.69423907715893078616e-13);
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type hx = ::xsimd::bitwise_cast<int_type>(x) >> 32;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(54), k);
                x = select(test, x * batch_type(18014398509481984ull), x);
            }
#endif
            hx += 0x3ff00000 - 0x3fe6a09e;
            k += (hx >> 20) - 0x3ff;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            hx = (hx & i_type(0x000fffff)) + 0x3fe6a09e;
            x = ::xsimd::bitwise_cast<double>(hx << 32 | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(x)));
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type hi = f - hfsq;
            hi = hi & ::xsimd::bitwise_cast<double>(constants::allbits<i_type>() << 32);
            batch_type lo = f - hi - hfsq + s * (hfsq + R);
            batch_type val_hi = hi * ivln10hi;
            batch_type y = dk * log10_2hi;
            batch_type val_lo = dk * log10_2lo + (lo + hi) * ivln10lo + lo * ivln10hi;
            batch_type w1 = y + val_hi;
            val_lo += (y - w1) + val_hi;
            val_hi = w1;
            batch_type r = val_lo + val_hi;
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log10(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            return detail::logN_complex_impl(z, std::log(10));
        }

        // log1p
        /* origin: boost/simd/arch/common/simd/function/log1p.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> log1p(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            const batch_type uf = self + batch_type(1.);
            auto isnez = (uf != batch_type(0.));
            i_type iu = ::xsimd::bitwise_cast<int_type>(uf);
            iu += 0x3f800000 - 0x3f3504f3;
            i_type k = (iu >> 23) - 0x7f;
            iu = (iu & i_type(0x007fffff)) + 0x3f3504f3;
            batch_type f = --(::xsimd::bitwise_cast<float>(iu));
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            /* correction term ~ log(1+x)-log(u), avoid underflow in c/u */
            batch_type c = select(batch_bool_cast<float>(k >= i_type(2)), batch_type(1.) - (uf - self), self - (uf - batch_type(1.))) / uf;
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, (hfsq + R), dk * constants::log_2lo<batch_type>() + c) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(uf >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log1p(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;
            const batch_type uf = self + batch_type(1.);
            auto isnez = (uf != batch_type(0.));
            i_type hu = ::xsimd::bitwise_cast<int_type>(uf) >> 32;
            hu += 0x3ff00000 - 0x3fe6a09e;
            i_type k = (hu >> 20) - 0x3ff;
            /* correction term ~ log(1+x)-log(u), avoid underflow in c/u */
            batch_type c = select(batch_bool_cast<double>(k >= i_type(2)), batch_type(1.) - (uf - self), self - (uf - batch_type(1.))) / uf;
            hu = (hu & i_type(0x000fffff)) + 0x3fe6a09e;
            batch_type f = ::xsimd::bitwise_cast<double>((hu << 32) | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(uf)));
            f = --f;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, hfsq + R, dk * constants::log_2lo<batch_type>() + c) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(uf >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log1p(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = typename batch_type::real_batch;
            batch_type u = 1 + self;
            batch_type logu = log(u);
            batch_type res = select(u == batch_type(1.),
                                    self,
                                    select(u.real() <= real_batch(0.),
                                           logu,
                                           logu * self / (u - batch_type(1.))));
            // Im(log(1 + z)) = arg(1 + z) has the sign of Im(z). Restore it.
            return { res.real(), copysign(res.imag(), self.imag()) };
        }

        // mod
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> mod(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return detail::apply([](T x, T y) noexcept -> T
                                 { return x % y; },
                                 self, other);
        }

        // nearbyint
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> nearbyint(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return self;
        }
        namespace detail
        {
            template <class A, class T>
            XSIMD_INLINE batch<T, A> nearbyintf(batch<T, A> const& self) noexcept
            {
                using batch_type = batch<T, A>;
                batch_type s = bitofsign(self);
                batch_type v = self ^ s;
                batch_type t2n = constants::twotonmb<batch_type>();
                batch_type d0 = v + t2n;
                detail::reassociation_barrier(d0, "prevent collapsing (v + 2^n) - 2^n back to v");
                batch_type d = d0 - t2n;
                return s ^ select(v < t2n, d, v);
            }
        }
        template <class A>
        XSIMD_INLINE batch<float, A> nearbyint(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return detail::nearbyintf(self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> nearbyint(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return detail::nearbyintf(self);
        }

        // nearbyint_as_int
        template <class T, class A, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> nearbyint_as_int(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return self;
        }

        // nearbyint_as_int
        template <class A>
        XSIMD_INLINE batch<as_integer_t<float>, A>
        nearbyint_as_int(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using U = as_integer_t<float>;
            return kernel::detail::apply_transform<U>([](float x) noexcept -> U
                                                      { return std::nearbyintf(x); },
                                                      self);
        }

        template <class A>
        XSIMD_INLINE batch<as_integer_t<double>, A>
        nearbyint_as_int(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using U = as_integer_t<double>;
            return kernel::detail::apply_transform<U>([](double x) noexcept -> U
                                                      { return std::nearbyint(x); },
                                                      self);
        }

        // nextafter
        namespace detail
        {
            template <class T, class A, bool is_int = std::is_integral_v<T>>
            struct nextafter_kernel
            {
                using batch_type = batch<T, A>;

                static XSIMD_INLINE batch_type next(batch_type const& b) noexcept
                {
                    return b;
                }

                static XSIMD_INLINE batch_type prev(batch_type const& b) noexcept
                {
                    return b;
                }
            };

            template <class T, class A>
            struct bitwise_cast_batch;

            template <class A>
            struct bitwise_cast_batch<float, A>
            {
                using type = batch<int32_t, A>;
            };

            template <class A>
            struct bitwise_cast_batch<double, A>
            {
                using type = batch<int64_t, A>;
            };

            template <class T, class A>
            struct nextafter_kernel<T, A, false>
            {
                using batch_type = batch<T, A>;
                using int_batch = typename bitwise_cast_batch<T, A>::type;
                using int_type = typename int_batch::value_type;

                static XSIMD_INLINE batch_type next(const batch_type& b) noexcept
                {
                    batch_type n = ::xsimd::bitwise_cast<T>(::xsimd::bitwise_cast<int_type>(b) + int_type(1));
#ifdef __FAST_MATH__
                    return n;
#else
                    return select(b == constants::infinity<batch_type>(), b, n);
#endif
                }

                static XSIMD_INLINE batch_type prev(const batch_type& b) noexcept
                {
                    batch_type p = ::xsimd::bitwise_cast<T>(::xsimd::bitwise_cast<int_type>(b) - int_type(1));
#ifdef __FAST_MATH__
                    return p;
#else
                    return select(b == constants::minusinfinity<batch_type>(), b, p);
#endif
                }
            };
        }
        template <class A, class T>
        XSIMD_INLINE batch<T, A> nextafter(batch<T, A> const& from, batch<T, A> const& to, requires_arch<common>) noexcept
        {
            using kernel = detail::nextafter_kernel<T, A>;
            return select(from == to, from,
                          select(to > from, kernel::next(from), kernel::prev(from)));
        }

        // pow
        /* origin: boost/simd/arch/common/simd/function/pow.hpp*/
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A, class T>
        XSIMD_INLINE batch<T, A> pow(batch<T, A> const& base, batch<T, A> const& exponent, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            const auto zero = batch_type(0.);
            const auto one = batch_type(1.);
            const auto infinite_exponent = isinf(exponent);
            // x^(+/-0), 1^y, and (-1)^(+/-inf) all evaluate to 1.
            const auto unit_result = exponent == zero || base == one || (base == -one && infinite_exponent);
            const auto zero_pow_positive = base == zero && exponent > zero;
            const auto log_arg = select(zero_pow_positive, one, abs(base));
            // Compute exp(0) for unit results to avoid invalid conversions on WASM.
            const auto exp_arg = select(unit_result, zero, exponent * log(log_arg));
            auto z = select(zero_pow_positive, zero, exp(exp_arg));
            const auto negative_base = base < zero;
            // y is odd iff |y| - 2*trunc(|y|/2) == 1. Avoid subtracting one,
            // which can round large even exponents to an even integer.
            const auto abs_exponent = abs(exponent);
            const auto half_trunc = trunc(abs_exponent * T(0.5));
            const auto rem = abs_exponent - (half_trunc + half_trunc);
            const auto odd_exponent = rem == one;
            const auto int_exponent = (rem == zero) || odd_exponent;
            z = select(odd_exponent && negative_base, -z, z);
            const auto invalid = negative_base && !(int_exponent || infinite_exponent);
            return select(invalid, constants::nan<batch_type>(), z);
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> pow(const batch<std::complex<T>, A>& a, const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            using cplx_batch = batch<std::complex<T>, A>;
            using real_batch = typename cplx_batch::real_batch;
            real_batch absa = abs(a);
            real_batch arga = arg(a);
            real_batch x = z.real();
            real_batch y = z.imag();
            real_batch r = pow(absa, x);
            real_batch theta = x * arga;
            real_batch ze(0);
            auto cond = (y == ze);
            r = select(cond, r, r * exp(-y * arga));
            theta = select(cond, theta, theta + y * log(absa));
            auto sincosTheta = xsimd::sincos(theta);
            return select(absa == ze, cplx_batch(ze), cplx_batch(r * sincosTheta.second, r * sincosTheta.first));
        }

        template <class A, class T>
        inline batch<std::complex<T>, A> pow(const batch<std::complex<T>, A>& a, const batch<T, A>& z, requires_arch<common>) noexcept
        {
            using cplx_batch = batch<std::complex<T>, A>;

            auto absa = abs(a);
            auto arga = arg(a);
            auto r = pow(absa, z);

            auto theta = z * arga;
            auto sincosTheta = xsimd::sincos(theta);
            return select(absa == 0, cplx_batch(0), cplx_batch(r * sincosTheta.second, r * sincosTheta.first));
        }

        template <class A, class T>
        inline batch<std::complex<T>, A> pow(const batch<T, A>& a, const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            return pow(batch<std::complex<T>, A> { a, batch<T, A> {} }, z);
        }

        // reciprocal
        template <class T, class A, class = std::enable_if_t<std::is_floating_point_v<T>>>
        XSIMD_INLINE batch<T, A> reciprocal(batch<T, A> const& self,
                                            requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            return div(batch_type(1), self);
        }

        // reduce_add
        template <class A, class T>
        XSIMD_INLINE std::complex<T> reduce_add(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            return { reduce_add(self.real()), reduce_add(self.imag()) };
        }

        template <class A, class T, class /*=std::enable_if_t<std::is_scalar_v<T>>*/>
        XSIMD_INLINE T reduce_add(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            alignas(A::alignment()) T buffer[batch<T, A>::size];
            self.store_aligned(buffer);
            T res = 0;
            for (T val : buffer)
            {
                res += val;
            }
            return res;
        }

        namespace detail
        {
            template <class T, T N>
            struct split_high
            {
                static constexpr T get(T i, T)
                {
                    return i < N ? (i + N) : ((i % N) + N);
                }
            };

            template <class Op, class A, class T>
            XSIMD_INLINE T reduce(Op, batch<T, A> const& self, std::integral_constant<unsigned, 1>) noexcept
            {
                return ::xsimd::kernel::first(self, A {});
            }

            template <class Op, class A, class T, unsigned Lvl>
            XSIMD_INLINE T reduce(Op op, batch<T, A> const& self, std::integral_constant<unsigned, Lvl>) noexcept
            {
                using index_type = as_unsigned_integer_t<T>;
                batch<T, A> split = swizzle(self, make_batch_constant<index_type, split_high<index_type, Lvl / 2>, A>());
                return reduce(op, op(split, self), std::integral_constant<unsigned, Lvl / 2>());
            }
        }

        // reduce_max
        template <class A, class T>
        XSIMD_INLINE T reduce_max(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::reduce([](batch<T, A> const& x, batch<T, A> const& y)
                                  { return max(x, y); },
                                  self, std::integral_constant<unsigned, batch<T, A>::size>());
        }

        // reduce_min
        template <class A, class T>
        XSIMD_INLINE T reduce_min(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::reduce([](batch<T, A> const& x, batch<T, A> const& y)
                                  { return min(x, y); },
                                  self, std::integral_constant<unsigned, batch<T, A>::size>());
        }

        // reduce_mul
        template <class A, class T>
        XSIMD_INLINE std::complex<T> reduce_mul(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            // FIXME: could do better
            alignas(A::alignment()) std::complex<T> buffer[batch<std::complex<T>, A>::size];
            self.store_aligned(buffer);
            std::complex<T> res = 1;
            for (auto val : buffer)
            {
                res *= val;
            }
            return res;
        }

        template <class A, class T, class /*=std::enable_if_t<std::is_scalar_v<T>>*/>
        XSIMD_INLINE T reduce_mul(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            alignas(A::alignment()) T buffer[batch<T, A>::size];
            self.store_aligned(buffer);
            T res = 1;
            for (T val : buffer)
            {
                res *= val;
            }
            return res;
        }

        // remainder
        template <class A>
        XSIMD_INLINE batch<float, A> remainder(batch<float, A> const& self, batch<float, A> const& other, requires_arch<common>) noexcept
        {
            batch<float, A> q = nearbyint(self / other);
            detail::reassociation_barrier(q, "prevent pulling multiply back through rounded quotient");
            return fnma(q, other, self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> remainder(batch<double, A> const& self, batch<double, A> const& other, requires_arch<common>) noexcept
        {
            batch<double, A> q = nearbyint(self / other);
            detail::reassociation_barrier(q, "prevent pulling multiply back through rounded quotient");
            return fnma(q, other, self);
        }
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> remainder(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            auto mod = self % other;
            return select(mod <= other / 2, mod, mod - other);
        }

        // select
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> select(batch_bool<T, A> const& cond, batch<std::complex<T>, A> const& true_br, batch<std::complex<T>, A> const& false_br, requires_arch<common>) noexcept
        {
            return { select(cond, true_br.real(), false_br.real()), select(cond, true_br.imag(), false_br.imag()) };
        }

        // sign
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> sign(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            batch_type res = select(self > batch_type(0), batch_type(1), batch_type(0)) - select(self < batch_type(0), batch_type(1), batch_type(0));
            return res;
        }

        namespace detail
        {
            template <class T, class A>
            XSIMD_INLINE batch<T, A> signf(batch<T, A> const& self) noexcept
            {
                using batch_type = batch<T, A>;
                batch_type res = select(self > batch_type(0.f), batch_type(1.f), batch_type(0.f)) - select(self < batch_type(0.f), batch_type(1.f), batch_type(0.f));
#ifdef XSIMD_NO_NANS
                return res;
#else
                return select(isnan(self), constants::nan<batch_type>(), res);
#endif
            }
        }

        template <class A>
        XSIMD_INLINE batch<float, A> sign(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signf(self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> sign(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signf(self);
        }
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> sign(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = typename batch_type::real_batch;
            auto rz = z.real();
            auto iz = z.imag();
            return select(rz != real_batch(0.),
                          batch_type(sign(rz)),
                          batch_type(sign(iz)));
        }

        // signnz
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> signnz(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            return (self >> (sizeof(T) * 8 - 1)) | batch_type(1.);
        }

        namespace detail
        {
            template <class T, class A>
            XSIMD_INLINE batch<T, A> signnzf(batch<T, A> const& self) noexcept
            {
                using batch_type = batch<T, A>;
#ifndef XSIMD_NO_NANS
                return select(isnan(self), constants::nan<batch_type>(), batch_type(1.) | (constants::signmask<batch_type>() & self));
#else
                return batch_type(1.) | (constants::signmask<batch_type>() & self);
#endif
            }
        }

        template <class A>
        XSIMD_INLINE batch<float, A> signnz(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signnzf(self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> signnz(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signnzf(self);
        }

        // sqrt
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> sqrt(batch<std::complex<T>, A> const& z, requires_arch<common>) noexcept
        {

            constexpr T csqrt_scale_factor = std::is_same_v<T, float> ? 6.7108864e7f : 1.8014398509481984e16;
            constexpr T csqrt_scale = std::is_same_v<T, float> ? 1.220703125e-4f : 7.450580596923828125e-9;
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = batch<T, A>;
            real_batch x = z.real();
            real_batch y = z.imag();
            real_batch sqrt_x = sqrt(fabs(x));
            real_batch sqrt_hy = sqrt(0.5 * fabs(y));
            auto cond = (fabs(x) > real_batch(4.) || fabs(y) > real_batch(4.));
            x = select(cond, x * 0.25, x * csqrt_scale_factor);
            y = select(cond, y * 0.25, y * csqrt_scale_factor);
            real_batch scale = select(cond, real_batch(2.), real_batch(csqrt_scale));
            real_batch r = abs(batch_type(x, y));

            auto condxp = x > real_batch(0.);
            real_batch t0 = select(condxp, xsimd::sqrt(0.5 * (r + x)), xsimd::sqrt(0.5 * (r - x)));
            real_batch r0 = scale * fabs((0.5 * y) / t0);
            t0 *= scale;
            real_batch t = select(condxp, t0, r0);
            r = select(condxp, r0, t0);
            batch_type resg = select(y < real_batch(0.), batch_type(t, -r), batch_type(t, r));
            real_batch ze(0.);

            return select(y == ze,
                          select(x < ze,
                                 batch_type(ze, copysign(sqrt_x, y)),
                                 batch_type(sqrt_x, y)),
                          select(x == ze,
                                 select(y > ze, batch_type(sqrt_hy, sqrt_hy), batch_type(sqrt_hy, -sqrt_hy)),
                                 resg));
        }

        // tgamma

        namespace detail
        {
            /* origin: boost/simd/arch/common/detail/common/stirling_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            struct stirling_kernel;

            template <class A>
            struct stirling_kernel<batch<float, A>>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    return horner<batch_type,
                                  0x3daaaaab,
                                  0x3b638e39,
                                  0xbb2fb930,
                                  0xb970b359>(x);
                }

                static XSIMD_INLINE batch_type split_limit() noexcept
                {
                    return batch_type(bit_cast<float>(uint32_t(0x41d628f6)));
                }

                static XSIMD_INLINE batch_type large_limit() noexcept
                {
                    return batch_type(bit_cast<float>(uint32_t(0x420c28f3)));
                }
            };

            /* origin: boost/simd/arch/common/simd/function/stirling.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class T, class A>
            XSIMD_INLINE batch<T, A> stirling(const batch<T, A>& a) noexcept
            {
                using batch_type = batch<T, A>;
                const batch_type stirlingsplitlim = stirling_kernel<batch_type>::split_limit();
                const batch_type stirlinglargelim = stirling_kernel<batch_type>::large_limit();
                batch_type x = select(a >= batch_type(0.), a, constants::nan<batch_type>());
                batch_type w = batch_type(1.) / x;
                w = fma(w, stirling_kernel<batch_type>::compute(w), batch_type(1.));
                batch_type y = exp(-x);
                auto test = (x < stirlingsplitlim);
                batch_type z = x - batch_type(0.5);
                z = select(test, z, batch_type(0.5) * z);
                batch_type v = exp(z * log(abs(x)));
                y *= v;
                y = select(test, y, y * v);
                y *= constants::sqrt_2pi<batch_type>() * w;
#ifdef __FAST_MATH__
                return y;
#else
                y = select(isinf(x), x, y);
                return select(x > stirlinglargelim, constants::infinity<batch_type>(), y);
#endif
            }

            /* origin: boost/simd/arch/common/detail/common/gamma_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            struct tgamma_kernel;

            template <class A>
            struct tgamma_kernel<batch<float, A>>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    return horner<batch_type,
                                  0x3f800000UL, //  9.999999757445841E-01
                                  0x3ed87799UL, //  4.227874605370421E-01
                                  0x3ed2d411UL, //  4.117741948434743E-01
                                  0x3da82a34UL, //  8.211174403261340E-02
                                  0x3d93ae7cUL, //  7.211014349068177E-02
                                  0x3b91db14UL, //  4.451165155708328E-03
                                  0x3ba90c99UL, //  5.158972571345137E-03
                                 0x3ad28b22UL //  1.606319369134976E-03
                                  >(x);
                }

                // tgamma overflows for every argument above this
                static XSIMD_INLINE batch_type overflow_limit() noexcept
                {
                    return batch_type(36.f);
                }
            };

            /* origin: boost/simd/arch/common/simd/function/gamma.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            XSIMD_INLINE B tgamma_large_negative(const B& a) noexcept
            {
                B st = stirling(a);
                B p = floor(a);
                B sgngam = select(is_even(p), -B(1.), B(1.));
                B z = a - p;
                auto test2 = z < B(0.5);
                z = select(test2, z - B(1.), z);
                z = a * sin(z, trigo_pi_tag());
                z = abs(z);
                return sgngam * constants::pi<B>() / (z * st);
            }

            template <class B, class BB>
            XSIMD_INLINE B tgamma_other(const B& a, const BB& test) noexcept
            {
                // The recurrence below takes one step per unit, and never ends once
                // x - 1 rounds to x, so overflowing lanes must not enter it.
                const auto overflow = a > tgamma_kernel<B>::overflow_limit();
                B x = select(test || overflow, B(2.), a);
                B z = B(1.);
                auto test1 = (x >= B(3.));
                while (any(test1))
                {
                    x = select(test1, x - B(1.), x);
                    z = select(test1, z * x, z);
                    test1 = (x >= B(3.));
                }
                test1 = (x < B(0.));
                while (any(test1))
                {
                    z = select(test1, z / x, z);
                    x = select(test1, x + B(1.), x);
                    test1 = (x < B(0.));
                }
                auto test2 = (x < B(2.));
                while (any(test2))
                {
                    z = select(test2, z / x, z);
                    x = select(test2, x + B(1.), x);
                    test2 = (x < B(2.));
                }
                x = z * tgamma_kernel<B>::compute(x - B(2.));
#ifndef XSIMD_NO_INFINITIES
                return select(overflow, constants::infinity<B>(), x);
#else
                return x;
#endif
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> tgamma(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            auto nan_result = (self < batch_type(0.) && is_flint(self));
#ifndef XSIMD_NO_NANS
            nan_result = isnan(self) || nan_result;
#endif
            batch_type q = abs(self);
            auto test = (self < batch_type(-33.));
            batch_type r = constants::nan<batch_type>();
            if (any(test))
            {
                r = detail::tgamma_large_negative(q);
                if (all(test))
                    return select(nan_result, constants::nan<batch_type>(), r);
            }
            batch_type r1 = detail::tgamma_other(self, test);
            batch_type r2 = select(test, r, r1);
#ifdef __FAST_MATH__
            return r2;
#else
            return select(self == batch_type(0.), copysign(constants::infinity<batch_type>(), self), select(nan_result, constants::nan<batch_type>(), r2));
#endif
        }


        namespace detail
        {
            // Right shift filling with zeros, for lanes whose sign bit is clear or
            // whose result is discarded. AVX2 and SSE have no 64-bit arithmetic shift.
            template <int N, class T, class A>
            XSIMD_INLINE batch<T, A> shift_right_zero(batch<T, A> const& x) noexcept
            {
                return ::xsimd::bitwise_cast<T>(::xsimd::bitwise_cast<std::make_unsigned_t<T>>(x) >> N);
            }

            // 2^k for integral k in double precision, as ldexp(1, to_int(k)) but
            // without the double to int64 conversion most ISAs lack: adding
            // 2^52 + 2^51 + 1023 leaves k + 1023 in the low mantissa bits, which
            // the shift moves into the exponent field.
            template <class A>
            XSIMD_INLINE batch<double, A> pow2_integral(batch<double, A> const& k) noexcept
            {
                const auto biased = k + batch<double, A>(6755399441055744. + 1023.);
                return ::xsimd::bitwise_cast<double>(::xsimd::bitwise_cast<int64_t>(biased) << 52);
            }
        }

        // tgamma, double precision
        //
        // Gamma(y) = exp((y - 1/2) log(y) - y + log(2 pi)/2 + S(1/y^2)/y) for y >= 8.
        // Smaller arguments are shifted up by 8, negative ones are reflected, and
        // every intermediate that would cost accuracy is carried as an unevaluated
        // sum hi + lo. Maximum error is below 1 ulp. The polynomials are Chebyshev
        // fits: stirling S on [0, 1/64], exp on [-log(2)/2, log(2)/2], sine and cosine of pi r on |r| <= 1/4.
        namespace detail
        {
            template <class A>
            struct tgamma_double
            {
                using batch_type = batch<double, A>;

                struct pair
                {
                    batch_type hi, lo;
                };

                // fma is only exact where the instruction exists
                static constexpr bool fused = std::is_base_of<fma3<sse4_2>, A>::value
                    || std::is_base_of<fma3<avx>, A>::value
                    || std::is_base_of<fma3<avx2>, A>::value
                    || std::is_base_of<fma3<avx2_128>, A>::value
                    || std::is_base_of<fma4, A>::value
                    || std::is_base_of<avx512f, A>::value
                    || std::is_base_of<neon64, A>::value;

                static XSIMD_INLINE batch_type exact(batch_type x) noexcept
                {
                    reassociation_barrier(x, "tgamma error term");
                    return x;
                }

                static XSIMD_INLINE pair two_sum(batch_type const& a, batch_type const& b) noexcept
                {
                    batch_type s = a + b;
                    reassociation_barrier(s, "tgamma two_sum");
                    batch_type v = s - a;
                    reassociation_barrier(v, "tgamma two_sum");
                    batch_type ea = a - exact(s - v);
                    reassociation_barrier(ea, "tgamma two_sum");
                    return { s, ea + exact(b - v) };
                }

                // two_sum for |a| >= |b| or a == 0
                static XSIMD_INLINE pair fast_two_sum(batch_type const& a, batch_type const& b) noexcept
                {
                    const batch_type s = exact(a + b);
                    return { s, exact(b - exact(s - a)) };
                }

                static XSIMD_INLINE pair two_prod(batch_type const& a, batch_type const& b) noexcept
                {
                    batch_type p = a * b;
                    reassociation_barrier(p, "tgamma two_prod");
                    if constexpr (fused)
                    {
                        return { p, fms(a, b, p) };
                    }
                    // Dekker, splitting by masking so that contraction cannot break it
                    const batch_type mask = ::xsimd::bit_cast<batch_type>(batch<uint64_t, A>(0xfffffffff8000000ULL));
                    const batch_type ah = a & mask, al = a - ah;
                    const batch_type bh = b & mask, bl = b - bh;
                    const batch_type e = exact(ah * bh - p);
                    return { p, exact(exact(e + ah * bl) + al * bh) + al * bl };
                }

                static XSIMD_INLINE pair mul(pair const& a, pair const& b) noexcept
                {
                    pair p = two_prod(a.hi, b.hi);
                    p.lo += a.hi * b.lo + a.lo * b.hi;
                    return p;
                }

                // x >= 8 and finite
                static XSIMD_INLINE pair log(batch_type const& x) noexcept
                {
                    // x = 2^k z with z in [0.7044, 1.4088). Entry i of the tables
                    // covers z's 128th of that range: inverse is close to 1/z, so
                    // r = z * inverse - 1 is below 2^-8, and hi + lo = -log(inverse).
                    alignas(64) static constexpr double inverse[128] = {
                        0x1.6a13400000000p+0, 0x1.6816000000000p+0, 0x1.661e400000000p+0, 0x1.642c000000000p+0,
                        0x1.623f200000000p+0, 0x1.6057800000000p+0, 0x1.5e75400000000p+0, 0x1.5c98000000000p+0,
                        0x1.5abfe00000000p+0, 0x1.58eca00000000p+0, 0x1.571e600000000p+0, 0x1.5554e00000000p+0,
                        0x1.5390200000000p+0, 0x1.51d0000000000p+0, 0x1.5014800000000p+0, 0x1.4e5d800000000p+0,
                        0x1.4cab000000000p+0, 0x1.4afd000000000p+0, 0x1.4953200000000p+0, 0x1.47ada00000000p+0,
                        0x1.460c400000000p+0, 0x1.446f200000000p+0, 0x1.42d5e00000000p+0, 0x1.4140c00000000p+0,
                        0x1.3fafa00000000p+0, 0x1.3e22600000000p+0, 0x1.3c98e00000000p+0, 0x1.3b13400000000p+0,
                        0x1.3991600000000p+0, 0x1.3813200000000p+0, 0x1.3698800000000p+0, 0x1.3521600000000p+0,
                        0x1.33ade00000000p+0, 0x1.323dc00000000p+0, 0x1.30d1200000000p+0, 0x1.2f67e00000000p+0,
                        0x1.2e02000000000p+0, 0x1.2c9f600000000p+0, 0x1.2b3fe00000000p+0, 0x1.29e3c00000000p+0,
                        0x1.288aa00000000p+0, 0x1.2734a00000000p+0, 0x1.25e1c00000000p+0, 0x1.2491e00000000p+0,
                        0x1.2345000000000p+0, 0x1.21fb200000000p+0, 0x1.20b4200000000p+0, 0x1.1f6fe00000000p+0,
                        0x1.1e2ea00000000p+0, 0x1.1cf0200000000p+0, 0x1.1bb4400000000p+0, 0x1.1a7b400000000p+0,
                        0x1.1944e00000000p+0, 0x1.1811200000000p+0, 0x1.16e0200000000p+0, 0x1.15b1a00000000p+0,
                        0x1.1485a00000000p+0, 0x1.135c200000000p+0, 0x1.1235400000000p+0, 0x1.1110c00000000p+0,
                        0x1.0feea00000000p+0, 0x1.0ecf000000000p+0, 0x1.0db1c00000000p+0, 0x1.0c96c00000000p+0,
                        0x1.0b7e200000000p+0, 0x1.0a67c00000000p+0, 0x1.0953a00000000p+0, 0x1.0841c00000000p+0,
                        0x1.0732200000000p+0, 0x1.0624a00000000p+0, 0x1.0519400000000p+0, 0x1.0410000000000p+0,
                        0x1.0308e00000000p+0, 0x1.0203c00000000p+0, 0x1.0100c00000000p+0, 0x1.ff7f400000000p-1,
                        0x1.fc06e00000000p-1, 0x1.f81e600000000p-1, 0x1.f445400000000p-1, 0x1.f07b200000000p-1,
                        0x1.ecbf800000000p-1, 0x1.e912200000000p-1, 0x1.e572a00000000p-1, 0x1.e1e0e00000000p-1,
                        0x1.de5c800000000p-1, 0x1.dae5000000000p-1, 0x1.d77a800000000p-1, 0x1.d41c600000000p-1,
                        0x1.d0ca600000000p-1, 0x1.cd84800000000p-1, 0x1.ca4a400000000p-1, 0x1.c71b800000000p-1,
                        0x1.c3f8000000000p-1, 0x1.c0dfa00000000p-1, 0x1.bdd1e00000000p-1, 0x1.bacec00000000p-1,
                        0x1.b7d5e00000000p-1, 0x1.b4e7400000000p-1, 0x1.b202a00000000p-1, 0x1.af27a00000000p-1,
                        0x1.ac56400000000p-1, 0x1.a98e200000000p-1, 0x1.a6cf600000000p-1, 0x1.a419800000000p-1,
                        0x1.a16c800000000p-1, 0x1.9ec8200000000p-1, 0x1.9c2c600000000p-1, 0x1.9998e00000000p-1,
                        0x1.970da00000000p-1, 0x1.948a600000000p-1, 0x1.920f000000000p-1, 0x1.8f9b600000000p-1,
                        0x1.8d2f600000000p-1, 0x1.8acae00000000p-1, 0x1.886dc00000000p-1, 0x1.8617c00000000p-1,
                        0x1.83c8e00000000p-1, 0x1.8180e00000000p-1, 0x1.7f3fc00000000p-1, 0x1.7d05600000000p-1,
                        0x1.7ad1800000000p-1, 0x1.78a4200000000p-1, 0x1.767d400000000p-1, 0x1.745c800000000p-1,
                        0x1.7242000000000p-1, 0x1.702d800000000p-1, 0x1.6e1ee00000000p-1, 0x1.6c16200000000p-1
                    };
                    alignas(64) static constexpr double hi[128] = {
                        -0x1.62fea1b35d086p-2, -0x1.5d5a6df553d2fp-2, -0x1.57bdf43c44bf8p-2, -0x1.52296073423d7p-2,
                        -0x1.4c9c826127ecap-2, -0x1.47172826bf6f9p-2, -0x1.4199d93d1eea4p-2, -0x1.3c23a772eb183p-2,
                        -0x1.36b518eba5152p-2, -0x1.314d991cebeb1p-2, -0x1.2bedae4d8eebep-2, -0x1.2694c11311392p-2,
                        -0x1.2142f750af393p-2, -0x1.1bf816355eb94p-2, -0x1.16b442ba83eaap-2, -0x1.11774022267fap-2,
                        -0x1.0c413275c00c2p-2, -0x1.07123e04a0fe2p-2, -0x1.01e95ce2212ffp-2, -0x1.f98eeecab9d38p-3,
                        -0x1.ef57d04d3ab1fp-3, -0x1.e52e69fe0b1edp-3, -0x1.db10a00ca19a4p-3, -0x1.d1004725b0239p-3,
                        -0x1.c6fcd56e7a2fep-3, -0x1.bd05bd8347f47p-3, -0x1.b31a6e7524229p-3, -0x1.a93bf3c8295e1p-3,
                        -0x1.9f69bb7023d4ap-3, -0x1.95a32fcf0cb7ap-3, -0x1.8be88ab32f9fbp-3, -0x1.82393254948b0p-3,
                        -0x1.78963353d4e19p-3, -0x1.6efe1cb6c2229p-3, -0x1.6571fae836c57p-3, -0x1.5bf12eb4c2770p-3,
                        -0x1.527bee49bc48cp-3, -0x1.49119632e9c5cp-3, -0x1.3fb17f5910171p-3, -0x1.365d93010a3d5p-3,
                        -0x1.2d1371c7fa277p-3, -0x1.23d428a41441cp-3, -0x1.1a9fe9e1c1964p-3, -0x1.11760821fa07ap-3,
                        -0x1.0856b359623c5p-3, -0x1.fe84379d006dbp-4, -0x1.ec6f1e3000c0cp-4, -0x1.da6cae373907ep-4,
                        -0x1.c880d21b157ffp-4, -0x1.b6a854da485d2p-4, -0x1.a4e1c00a1d3acp-4, -0x1.933105d4d6786p-4,
                        -0x1.8192e0f3459ebp-4, -0x1.7007a4adb5e95p-4, -0x1.5e917ad8ee658p-4, -0x1.4d2d0dd185e8bp-4,
                        -0x1.3bdaac7c6fb40p-4, -0x1.2a9aa64372f19p-4, -0x1.196f2913bda9dp-4, -0x1.0854cb592f204p-4,
                        -0x1.ee97affe61b10p-5, -0x1.ccacfcdc36ec6p-5, -0x1.aae6550e78368p-5, -0x1.894081486123ep-5,
                        -0x1.67bfe32be89f0p-5, -0x1.46613d4166da5p-5, -0x1.25251ef73b3d5p-5, -0x1.040c189cf8040p-5,
                        -0x1.c62d76bf5c864p-6, -0x1.8483628ace69ap-6, -0x1.431b02579c69cp-6, -0x1.01f5658735842p-6,
                        -0x1.82273a352ef12p-7, -0x1.00dd97538fd62p-7, -0x1.003f958d5869fp-8, 0x1.01a065b67fa9ap-10,
                        0x1.fe8bc6d5c027bp-8, 0x1.fc542b24ecea6p-7, 0x1.7bb5c08784178p-6, 0x1.f84a90eff4bafp-6,
                        0x1.39f8cba4143b6p-5, 0x1.7755f767627a3p-5, 0x1.b43f8b167cb80p-5, 0x1.f0b42c05ab3c1p-5,
                        0x1.165b66ec33b0bp-4, 0x1.34265964333dfp-4, 0x1.51b83bf245e69p-4, 0x1.6f14e0b033575p-4,
                        0x1.8c3cef65654d0p-4, 0x1.a92ee3a6b55eep-4, 0x1.c5edacf7efad7p-4, 0x1.e278f6e4f12f3p-4,
                        0x1.fed1932000ac7p-4, 0x1.0d7b9dcde53c2p-3, 0x1.1b769053e82eep-3, 0x1.2958f782e4168p-3,
                        0x1.3723e702fbcd3p-3, 0x1.44d6bacdb9d34p-3, 0x1.5271fb3aec285p-3, 0x1.5ff6cf0b5e018p-3,
                        0x1.6d649c726e7a4p-3, 0x1.7abc962210933p-3, 0x1.87fd8d52d3a45p-3, 0x1.952959d01efb9p-3,
                        0x1.a23f6dff030f7p-3, 0x1.af4076e8fd37cp-3, 0x1.bc2bea439e1e3p-3, 0x1.c9031c7a7be26p-3,
                        0x1.d5c589b5ba13ep-3, 0x1.e273f0e37090dp-3, 0x1.ef0e74be9437ap-3, 0x1.fb953ad6bf4bfp-3,
                        0x1.040435cbbbe1cp-2, 0x1.0a3419279fed7p-2, 0x1.105a5e9b38c59p-2, 0x1.167772bb12290p-2,
                        0x1.1c8b1c96e7f1dp-2, 0x1.2295ccbd51739p-2, 0x1.28974c3e41717p-2, 0x1.2e8fb9ae5f2bap-2,
                        0x1.347f8ba9e3cdep-2, 0x1.3a668e56fa58ep-2, 0x1.40448d68b4617p-2, 0x1.461a5c221a6c4p-2,
                        0x1.4be77157bc922p-2, 0x1.51ac4c732314ep-2, 0x1.576916f4ac66ap-2, 0x1.5d1da1f5e5414p-2
                    };
                    alignas(64) static constexpr double lo[128] = {
                        0x1.e4ca682cdad9fp-60, 0x1.5b2cd07ff4c68p-56, 0x1.0d8bb168dda9bp-56, 0x1.47c0919cb47f2p-56,
                        -0x1.ed3ad405de3adp-57, -0x1.82bcdc44f46e4p-56, -0x1.936be766a03dcp-57, 0x1.aad3c2510a1fbp-56,
                        0x1.b89e555bbdddcp-56, 0x1.eb018c7e8ab6cp-56, -0x1.36100c82fc5a8p-56, 0x1.96668c3fb93bdp-56,
                        0x1.dee13f2e0515fp-58, 0x1.0958a02185c47p-56, -0x1.153a6c3c2de2ep-57, -0x1.69fef61938ee8p-56,
                        0x1.9dc9b138ec1d8p-56, 0x1.003c92f91c73fp-56, -0x1.0ec4ca087589ep-56, 0x1.b409af6b1fe8ap-57,
                        -0x1.fb581dd77e98cp-57, 0x1.129360b04a182p-57, -0x1.982f175f36f94p-57, 0x1.bd45731b68756p-57,
                        0x1.b4999218c6051p-57, -0x1.97889e820a3d2p-57, -0x1.8ecd47dac951cp-58, -0x1.d0d831f824a79p-57,
                        0x1.076cdbe04abd7p-57, 0x1.3d94be0f92859p-58, 0x1.039bc55ddc75ap-59, 0x1.1f4867a72d9f3p-57,
                        0x1.326f99939a6bcp-57, -0x1.04657267c1ff2p-57, 0x1.6c15a78071d55p-58, -0x1.0e6e5764e8557p-59,
                        0x1.d5d761d30c63fp-58, 0x1.73535364bd948p-59, 0x1.9b4989bd7176fp-57, -0x1.1a9075f8194bep-57,
                        -0x1.5a92c72b2025fp-57, 0x1.add8799ce8353p-57, -0x1.9cc861e5a1296p-60, 0x1.cc252b7a02b4cp-59,
                        0x1.87debf6ae3e5ep-57, -0x1.86de2b4b3000bp-59, 0x1.2ca7308884880p-60, -0x1.25f474aa54b36p-58,
                        -0x1.193ea66d9aa1ap-58, -0x1.4fbfb5d36b008p-58, 0x1.3fec6e9bc8710p-60, -0x1.10d345c11988ap-58,
                        -0x1.f74a97beb0460p-58, -0x1.98d59bbe9d929p-58, 0x1.0cb5a379598b9p-62, -0x1.08baaf2ee16f3p-66,
                        -0x1.97ed3d8d0ea1cp-61, 0x1.8bf764ec106c4p-59, 0x1.7364da64a3239p-59, -0x1.3438a40905d03p-58,
                        0x1.25f11d7034b3dp-61, 0x1.4ffefb00ece3bp-61, -0x1.ffd3278214902p-59, 0x1.96fbabf992ea1p-60,
                        0x1.a2dddaf7e2133p-61, 0x1.7d4ddf1929480p-60, -0x1.182b8152d8f9fp-59, 0x1.8ee777c5dff5dp-59,
                        -0x1.f79b7e612efdep-60, -0x1.a4dc761236d50p-61, 0x1.2e5748136be78p-60, 0x1.6c8368a59d82fp-63,
                        0x1.23fcda98ba2c8p-63, -0x1.24e7f5a16a74ep-61, -0x1.9af7200fe4aadp-62, 0x1.68b54bf0e9bbbp-64,
                        -0x1.76aaee0206933p-63, -0x1.19163dc27aa01p-61, -0x1.1668da90b835cp-60, -0x1.be456f64e776ap-60,
                        0x1.12a6ff8d92964p-59, 0x1.18e80ad06ac97p-59, -0x1.5f5d70a20cce1p-59, -0x1.d8f5863bb25d2p-59,
                        0x1.ccc3b0c2fe056p-58, 0x1.16e73e7ccf2f6p-59, 0x1.cf3c17642244bp-59, 0x1.84a2de86262e0p-59,
                        0x1.2fbe7be28c2c2p-60, 0x1.40ebca331955cp-58, 0x1.917bec4c62d61p-58, -0x1.2aec269278259p-58,
                        0x1.d622ffd5e4a93p-58, -0x1.5cc69a4746d15p-57, 0x1.b3c637e5d4216p-60, -0x1.94e3004265260p-58,
                        0x1.5475ba6592059p-58, -0x1.96261fbc20006p-58, -0x1.bae0b8ab7e3f1p-57, 0x1.27469642e215ap-57,
                        0x1.fbf305a784579p-57, -0x1.da8485854aed1p-57, 0x1.c3372ef99cb58p-58, -0x1.703acc52c9008p-57,
                        0x1.cae714b6e6813p-58, -0x1.197d37eb628e0p-57, -0x1.d113a30d738bcp-58, -0x1.6e8de4c469e86p-57,
                        -0x1.c8001f79a1f1bp-58, 0x1.a95713561a997p-57, 0x1.820ab4c05daf5p-58, -0x1.ba968bccd8156p-58,
                        -0x1.fb4f69b4ab812p-56, 0x1.2d3db7ea4e7a4p-56, -0x1.ef5e99ff7430ap-56, -0x1.e2bda9bb83078p-56,
                        -0x1.ebd6c292292aap-57, 0x1.9eb9535e7544cp-57, -0x1.54deacdb37f21p-58, -0x1.194a360a26dd1p-57,
                        0x1.d83ab894d89f2p-56, -0x1.4d707d7ed83fdp-56, -0x1.78dee89ff9b77p-58, -0x1.4c96a8c7dd683p-58,
                        -0x1.653c6eb5ccddfp-58, 0x1.f3e896fc2ed4cp-59, 0x1.45f4d9ff72034p-56, 0x1.64164d45b242dp-57
                    };
                    using int_type = batch<int64_t, A>;
                    const int_type ix = ::xsimd::bitwise_cast<int64_t>(x);
                    const int_type tmp = ix - int_type(0x3fe6900900000000LL);
                    const int_type i = shift_right_zero<45>(tmp) & int_type(127);
                    const batch_type z = ::xsimd::bitwise_cast<double>(ix - (tmp & int_type(~0xfffffffffffffLL)));
                    // k is in [0, 2^11): or-ing it into 2^52 converts it
                    const batch_type k = ::xsimd::bitwise_cast<double>(shift_right_zero<52>(tmp) | int_type(0x4330000000000000LL)) - batch_type(0x1p52);
                    // inverse has 20 bits: both products and the subtraction are exact
                    const batch_type inv = batch_type::gather(inverse, i);
                    const batch_type zh = z & ::xsimd::bit_cast<batch_type>(batch<uint64_t, A>(0xffffffff00000000ULL));
                    const pair r = two_sum(exact(zh * inv - batch_type(1.)), exact((z - zh) * inv));
                    // log(1 + r) = r - r^2/2 + r^3 P(r), and k * ln2_hi is exact
                    const batch_type r2 = r.hi * r.hi;
                    const batch_type poly = fma(r2, fma(r2, batch_type(1. / 7.), fma(r.hi, batch_type(-1. / 6.), batch_type(1. / 5.))),
                                                fma(r.hi, batch_type(-1. / 4.), batch_type(1. / 3.)));
                    const pair u = fast_two_sum(k * batch_type(0x1.62e42fefa3800p-1), batch_type::gather(hi, i));
                    const pair v = fast_two_sum(u.hi, r.hi);
                    const batch_type tail = u.lo + v.lo + k * batch_type(0x1.ef35793c76730p-45) + batch_type::gather(lo, i)
                        + r.lo * (batch_type(1.) - r.hi) + r2 * (r.hi * poly - batch_type(0.5));
                    return fast_two_sum(v.hi, tail);
                }

                // sin(pi r) for |r| <= 1/2
                static XSIMD_INLINE pair sinpi(batch_type const& r) noexcept
                {
                    const batch_type ar = abs(r);
                    const auto small = ar <= batch_type(0.25);
                    // past 1/4, use cos(pi (1/2 - |r|))
                    const batch_type t = select(small, ar, batch_type(0.5) - ar);
                    const batch_type u = t * t;
                    pair s = two_prod(t, batch_type(0x1.921fb54442d18p+1));
                    s.lo += t * batch_type(0x1.1a62633145c07p-53) + t * u * horner<batch_type,
                                               0xc014abbce625be53ULL, // -5.16771278004997025590e+00
                                               0x400466bc6775aae1ULL, // 2.55016403987734507908e+00
                                               0xbfe32d2cce62b872ULL, // -5.99264529320647776345e-01
                                               0x3fb50783486facaaULL, // 8.21458865972767571240e-02
                                               0xbf7e3074d2614b2dULL, // -7.37043031229482354522e-03
                                               0x3f3e8f036bcd3237ULL, // 4.66287932614748085788e-04
                                               0xbef6cc577dadd922ULL  // -2.17420673424780053315e-05
                                               >(u);
                    const pair sn = fast_two_sum(s.hi, s.lo);
                    // the leading term -(pi t)^2/2 is large enough to need both halves
                    const pair u2 = two_prod(t, t);
                    const batch_type c0(-0x1.3bd3cc9be45dep+2);
                    const pair c = two_prod(u2.hi, c0);
                    pair cs = fast_two_sum(batch_type(1.), c.hi);
                    cs.lo += c.lo + u2.lo * c0 + u2.hi * batch_type(-0x1.692b71366cc04p-52) + u * u * horner<batch_type,
                                               0x40103c1f081b5ac0ULL, // 4.05871212641676493149e+00
                                               0xbff55d3c7e3cb241ULL, // -1.33526276885380945636e+00
                                               0x3fce1f5068688d5bULL, // 2.35330630283992231488e-01
                                               0xbf9a6d1eef479be1ULL, // -2.58068879647018779855e-02
                                               0x3f5f9ce245cada0bULL, // 1.92949387489494100616e-03
                                               0xbf1b2f3eb054afcdULL  // -1.03700829715946271571e-04
                                               >(u);
                    cs = fast_two_sum(cs.hi, cs.lo);
                    const batch_type sign = select(r < batch_type(0.), batch_type(-1.), batch_type(1.));
                    return { select(small, sn.hi, cs.hi) * sign, select(small, sn.lo, cs.lo) * sign };
                }

                static XSIMD_INLINE batch_type compute(batch_type const& self) noexcept
                {
                    const batch_type one(1.), zero(0.);
                    const batch_type ax = abs(self);
                    const auto negative = self < zero;
                    // there Gamma(x) rounds to 1/x
                    const auto tiny = ax < batch_type(0x1p-54);
                    // Gamma overflows past 171.7 and underflows below -184
                    const batch_type q = select(tiny, one, select(ax > batch_type(200.), batch_type(200.), ax));

                    // Gamma(q) = Gamma(y) / prod
                    pair y { q, zero }, prod { one, zero };
                    const auto small = q < batch_type(8.);
                    if (any(small))
                    {
                        const pair shifted = fast_two_sum(batch_type(8.), q);
                        y = { select(small, shifted.hi, q), select(small, shifted.lo, zero) };
                        // q (q + 1) ... (q + 7) = u (u + 6) (u + 10) (u + 12), u = q^2 + 7 q
                        const pair q2 = two_prod(q, q);
                        const pair q7 = two_prod(q, batch_type(7.));
                        pair u = two_sum(q7.hi, q2.hi);
                        u = two_sum(u.hi, u.lo + q7.lo + q2.lo);
                        auto plus = [&u](double c) noexcept
                        {
                            pair v = two_sum(u.hi, batch_type(c));
                            v.lo += u.lo;
                            return v;
                        };
                        const pair p = mul(mul(u, plus(6.)), mul(plus(10.), plus(12.)));
                        prod = { select(small, p.hi, one), select(small, p.lo, zero) };
                    }

                    // lg = log(Gamma(y))
                    const pair l = log(y.hi);
                    const batch_type a = y.hi - batch_type(0.5);
                    pair al = two_prod(a, l.hi);
                    al.lo += a * l.lo;
                    const pair s1 = fast_two_sum(al.hi, -y.hi);
                    const pair s2 = fast_two_sum(s1.hi, batch_type(0x1.d67f1c864beb5p-1));
                    const batch_type w = one / y.hi;
                    const batch_type z = w * w;
                    batch_type lo = al.lo + s1.lo + s2.lo + batch_type(-0x1.65b5a1b7ff5dfp-55);
                    lo += w * horner<batch_type,
                                               0x3fb5555555555555ULL, // 8.33333333333333287074e-02
                                               0xbf66c16c16c149f4ULL, // -2.77777777777398794667e-03
                                               0x3f4a01a017dcf9e1ULL, // 7.93650789752405852635e-04
                                               0xbf438134d4f8896fULL, // -5.95236584505704868601e-04
                                               0x3f4b92c33f9445e5ULL, // 8.41470085250314706916e-04
                                               0xbf5ef8d748aeb0f2ULL, // -1.89038299388771509693e-03
                                               0x3f74bffc9d8b455bULL  // 5.06590536015613223525e-03
                                               >(z);
                    // y.lo times the derivative log(y) - 1/(2 y)
                    lo += y.lo * (l.hi - batch_type(0.5) * w);
                    const pair lg = fast_two_sum(s2.hi, lo);

                    // Gamma(y) = (eh + el) 2^k
                    const batch_type k = nearbyint(lg.hi * batch_type(0x1.71547652b82fep+0));
                    batch_type rh = lg.hi - k * batch_type(0x1.62e42fefa3800p-1);
                    reassociation_barrier(rh, "tgamma range reduction");
                    const pair red = two_sum(rh, lg.lo - k * batch_type(0x1.ef35793c76730p-45));
                    const batch_type r = red.hi;
                    pair ex = fast_two_sum(one, r);
                    ex.lo += r * r * horner<batch_type,
                                               0x3fe0000000000000ULL, // 5.00000000000000000000e-01
                                               0x3fc5555555555557ULL, // 1.66666666666666712926e-01
                                               0x3fa5555555555556ULL, // 4.16666666666666712926e-02
                                               0x3f811111111100bcULL, // 8.33333333332608033883e-03
                                               0x3f56c16c16c1623bULL, // 1.38888888888834163664e-03
                                               0x3f2a01a01abf949aULL, // 1.98412698750126414732e-04
                                               0x3efa01a01a71a6e5ULL, // 2.48015873264621892786e-05
                                               0x3ec71de01facb5a2ULL, // 2.75572551568818722084e-06
                                               0x3e927e4daaf8a152ULL, // 2.75572726390304325701e-07
                                               0x3e5af4e5b663facaULL, // 2.51053181793717543282e-08
                                               0x3e21f7458843301eULL  // 2.09150658085947127606e-09
                                               >(r) + red.lo * ex.hi;
                    ex = fast_two_sum(ex.hi, ex.lo);

                    pair num = ex, den = prod;
                    if (any(negative))
                    {
                        // Gamma(-q) = -pi / (q sin(pi q) Gamma(q))
                        // the phase comes from the argument itself, as the clamped
                        // q = 200 is an integer and would read as a pole
                        const batch_type n = nearbyint(ax);
                        const pair sn = sinpi(ax - n);
                        const pair pp = mul(prod, { batch_type(0x1.921fb54442d18p+1), batch_type(0x1.1a62633145c07p-53) });
                        const pair qs = mul(mul({ q, zero }, sn), ex);
                        const batch_type half = n * batch_type(0.5);
                        const batch_type flip = select(floor(half) != half, one, -one);
                        num = { select(negative, pp.hi * flip, ex.hi), select(negative, pp.lo * flip, ex.lo) };
                        den = { select(negative, qs.hi, prod.hi), select(negative, qs.lo, prod.lo) };
                    }

                    // (num.hi + num.lo) / (den.hi + den.lo)
                    const batch_type qh = num.hi / den.hi;
                    const pair back = two_prod(qh, den.hi);
                    const batch_type res = qh + (exact(exact(num.hi - back.hi) - back.lo) + num.lo - qh * den.lo) / den.hi;

                    // two steps, as 2^k alone may overflow or underflow
                    const batch_type ks = select(negative, -k, k);
                    const batch_type k1 = floor(ks * batch_type(0.5));
                    batch_type result = exact(res * pow2_integral(k1)) * pow2_integral(ks - k1);

                    result = select(tiny, one / self, result);
                    auto invalid = negative && is_flint(self);
#ifndef XSIMD_NO_INFINITIES
                    invalid = invalid || self == -constants::infinity<batch_type>();
                    result = select(self == constants::infinity<batch_type>(), self, result);
#endif
#ifndef XSIMD_NO_NANS
                    invalid = invalid || isnan(self);
#endif
                    return select(invalid, constants::nan<batch_type>(), result);
                }
            };
        }

        template <class A>
        XSIMD_INLINE batch<double, A> tgamma(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return detail::tgamma_double<A>::compute(self);
        }

    }

}

#endif
