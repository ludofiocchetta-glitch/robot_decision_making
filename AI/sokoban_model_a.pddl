(define (domain sokoban-model-a)
  (:requirements :strips :typing :action-costs)

  (:types
    loc dir box
  )

  (:predicates
    (robot-at ?l - loc)
    (box-at ?b - box ?l - loc)
    (clear ?l - loc)
    (adj ?from - loc ?to - loc ?d - dir)
    (is-goal ?l - loc)
    (non-goal ?l - loc)
    (target-filled ?l - loc)   ;; used for cases 1 and 3
    (keep-on-goal)             ;; enabled for cases 1 and 3
    (remove-on-goal)           ;; enabled for case 2 (box removal)
    (box-done ?b - box)        ;; used for case 2
  )

  (:functions
    (total-cost)
  )

  ;; Move one cell in direction ?d
  (:action move
    :parameters (?from - loc ?to - loc ?d - dir)
    :precondition (and
      (robot-at ?from)
      (adj ?from ?to ?d)
      (clear ?to)
    )
    :effect (and
      (not (robot-at ?from))
      (robot-at ?to)
      (not (clear ?to))
      (clear ?from)
      (increase (total-cost) 1)
    )
  )

  ;; Push between two non-goal cells (all cases)
  (:action push
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (robot-at ?rpos)
      (box-at ?b ?bpos)
      (non-goal ?bpos)
      (non-goal ?tpos)
      (adj ?rpos ?bpos ?d)
      (adj ?bpos ?tpos ?d)
      (clear ?tpos)
    )
    :effect (and
      (not (robot-at ?rpos))
      (robot-at ?bpos)
      (not (box-at ?b ?bpos))
      (box-at ?b ?tpos)
      (clear ?rpos)
      (not (clear ?tpos))
      (increase (total-cost) 1)
    )
  )

  ;; Push from a non-goal cell onto a goal cell (cases 1 and 3)
  (:action push-to-goal
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (keep-on-goal)
      (robot-at ?rpos)
      (box-at ?b ?bpos)
      (non-goal ?bpos)
      (is-goal ?tpos)
      (adj ?rpos ?bpos ?d)
      (adj ?bpos ?tpos ?d)
      (clear ?tpos)
    )
    :effect (and
      (not (robot-at ?rpos))
      (robot-at ?bpos)
      (not (box-at ?b ?bpos))
      (box-at ?b ?tpos)
      (target-filled ?tpos)
      (clear ?rpos)
      (not (clear ?tpos))
      (increase (total-cost) 1)
    )
  )

  ;; Push from a goal cell onto a non-goal cell (cases 1 and 3)
  (:action push-from-goal
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (keep-on-goal)
      (robot-at ?rpos)
      (box-at ?b ?bpos)
      (is-goal ?bpos)
      (non-goal ?tpos)
      (adj ?rpos ?bpos ?d)
      (adj ?bpos ?tpos ?d)
      (clear ?tpos)
    )
    :effect (and
      (not (robot-at ?rpos))
      (robot-at ?bpos)
      (not (box-at ?b ?bpos))
      (box-at ?b ?tpos)
      (not (target-filled ?bpos))
      (clear ?rpos)
      (not (clear ?tpos))
      (increase (total-cost) 1)
    )
  )

  ;; Push from a goal cell onto another goal cell (cases 1 and 3)
  (:action push-goal-to-goal
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (keep-on-goal)
      (robot-at ?rpos)
      (box-at ?b ?bpos)
      (is-goal ?bpos)
      (is-goal ?tpos)
      (adj ?rpos ?bpos ?d)
      (adj ?bpos ?tpos ?d)
      (clear ?tpos)
    )
    :effect (and
      (not (robot-at ?rpos))
      (robot-at ?bpos)
      (not (box-at ?b ?bpos))
      (box-at ?b ?tpos)
      (not (target-filled ?bpos))
      (target-filled ?tpos)
      (clear ?rpos)
      (not (clear ?tpos))
      (increase (total-cost) 1)
    )
  )

  ;; Push onto the target cell and remove the box (case 2)
  (:action push-remove
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (remove-on-goal)
      (robot-at ?rpos)
      (box-at ?b ?bpos)
      (non-goal ?bpos)
      (is-goal ?tpos)
      (adj ?rpos ?bpos ?d)
      (adj ?bpos ?tpos ?d)
      (clear ?tpos)
    )
    :effect (and
      (not (robot-at ?rpos))
      (robot-at ?bpos)
      (not (box-at ?b ?bpos))
      (box-done ?b)
      (clear ?rpos)
      (increase (total-cost) 1)
    )
  )
)