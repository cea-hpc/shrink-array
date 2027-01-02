/*
 * Copyright 2027 CEA (www.cea.fr)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

/**
 * @file memory_budget_check.h
 * @brief Where the library looks at the memory budget (chunk/memory_budget.h): the verbs of the
 *        phase ends.
 */

namespace shrink_array::internal
{

/// @brief Look at the process's memory and call the budget's handler if it is due. Nothing without
///        a budget (one relaxed load), inside a parallel region or a handler, or under a
///        MemoryBudgetHold.
extern void check_memory_budget() noexcept;

/// @brief No check on this thread while it lives: a phase end made of several steps checks once,
///        after the last.
class MemoryBudgetHold
{
  public:
    MemoryBudgetHold() noexcept;
    ~MemoryBudgetHold();
    MemoryBudgetHold(const MemoryBudgetHold&)            = delete;
    MemoryBudgetHold& operator=(const MemoryBudgetHold&) = delete;
    MemoryBudgetHold(MemoryBudgetHold&&)                 = delete;
    MemoryBudgetHold& operator=(MemoryBudgetHold&&)      = delete;
};

/// @brief check_memory_budget() at the end of the scope, unless an exception leaves it.
class MemoryBudgetCheck
{
  public:
    MemoryBudgetCheck() noexcept;
    ~MemoryBudgetCheck();
    MemoryBudgetCheck(const MemoryBudgetCheck&)            = delete;
    MemoryBudgetCheck& operator=(const MemoryBudgetCheck&) = delete;
    MemoryBudgetCheck(MemoryBudgetCheck&&)                 = delete;
    MemoryBudgetCheck& operator=(MemoryBudgetCheck&&)      = delete;

  private:
    int exceptions_; ///< in flight when the scope was entered
};

} // namespace shrink_array::internal
