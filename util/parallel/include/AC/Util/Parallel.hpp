#ifndef AC_UTIL_PARALLEL_HPP
#define AC_UTIL_PARALLEL_HPP

#if defined(AC_DEP_PARALLEL_PPL)
#   include <ppl.h>
#elif defined(AC_DEP_PARALLEL_OPENMP)
#else
#   include "AC/Util/ThreadPool.hpp"

namespace ac::util::detail
{
    inline std::size_t parallelThreads() noexcept
    {
        static const std::size_t threads = ThreadPool::hardwareThreads();
        return threads;
    }

    inline ThreadPool& parallelPool()
    {
        static ThreadPool pool{ parallelThreads() };
        return pool;
    }
}

#endif

namespace ac::util
{
    template <typename IndexType, typename F>
    void parallelFor(IndexType first, IndexType last, F&& func);
}

template <typename IndexType, typename F>
inline void ac::util::parallelFor(const IndexType first, const IndexType last, F&& func)
{
#if defined(AC_DEP_PARALLEL_PPL)
    Concurrency::parallel_for(first, last, std::forward<F>(func), Concurrency::static_partitioner());
#elif defined(AC_DEP_PARALLEL_OPENMP)
#   pragma omp parallel for schedule(guided)
    for (IndexType i = first; i < last; i++) func(i);
#else
    if (last > first)
    {
        auto threads = ac::util::detail::parallelThreads();
        auto range = static_cast<std::size_t>(last - first);

        if (threads > 1 && range > 1)
        {
            auto& pool = ac::util::detail::parallelPool();

            auto workers = threads < range ? threads : range;

            auto blocks = range / workers;
            auto remain = range % workers;

            std::vector<std::future<void>> tasks{};
            tasks.reserve(workers);

            for (std::size_t i = 0; i < workers; i++)
            {
                auto begin = first + static_cast<IndexType>(i * blocks + (i < remain ? i : remain));
                auto end = begin + static_cast<IndexType>(blocks + (i < remain ? 1 : 0));
                tasks.emplace_back(pool.exec([&](const IndexType startIdx, const IndexType endIdx) { for (IndexType idx = startIdx; idx < endIdx; idx++) func(idx); }, begin, end));
            }

            for (auto&& task : tasks) task.wait();
        }
        else for (IndexType i = first; i < last; i++) func(i);
    }
#endif
}

#endif
