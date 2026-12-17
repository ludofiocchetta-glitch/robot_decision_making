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
    (target-filled ?l - loc)   ;; for case 1 and 3
    (box-done ?b - box)        ;; for case 2 (deletion)
  )

  (:functions
    (total-cost)
  )

  ;; movement of one cell in direction of ?d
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

  ;; standard push (case 1 and 3)
  (:action push
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (robot-at ?rpos)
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

  ;; push when deleting the box when reach the target (case 2)
  (:action push-remove
    :parameters (?rpos - loc ?bpos - loc ?tpos - loc ?d - dir ?b - box)
    :precondition (and
      (robot-at ?rpos)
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