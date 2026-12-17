(define (domain sokoban-model-b)
  (:requirements :strips :typing :action-costs)

  (:types
    loc dir box
  )

  (:predicates
    (robot-at ?l - loc)
    (facing ?d - dir)
    (box-at ?b - box ?l - loc)
    (clear ?l - loc)
    (adj ?from - loc ?to - loc ?d - dir)
    (left-dir ?d1 - dir ?d2 - dir)
    (right-dir ?d1 - dir ?d2 - dir)
    (is-goal ?l - loc)
    (box-done ?b - box)
  )

  (:functions
    (total-cost)
  )

  (:action turn_left_90
    :parameters (?from - dir ?to - dir)
    :precondition (and
      (facing ?from)
      (left-dir ?from ?to)
    )
    :effect (and
      (not (facing ?from))
      (facing ?to)
      (increase (total-cost) 1)
    )
  )

  (:action turn_right_90
    :parameters (?from - dir ?to - dir)
    :precondition (and
      (facing ?from)
      (right-dir ?from ?to)
    )
    :effect (and
      (not (facing ?from))
      (facing ?to)
      (increase (total-cost) 1)
    )
  )

  ;; go ahead of one cell (drive)
  (:action f
    :parameters (?from - loc ?to - loc ?d - dir)
    :precondition (and
      (robot-at ?from)
      (facing ?d)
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

  ;; push the box in front of it (case 1 and 3)
  (:action push
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (robot-at ?rpos)
      (facing ?d)
      (box-at ?b ?bpos)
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

  ;; push the box on target and delete it (case 2)
  (:action push-remove
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (robot-at ?rpos)
      (facing ?d)
      (box-at ?b ?bpos)
      (adj ?rpos ?bpos ?d)
      (adj ?bpos ?tpos ?d)
      (is-goal ?tpos)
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